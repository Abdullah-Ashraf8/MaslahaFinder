"""Unified search engine facade for MaslahaFinder (Issue #23).

This module is the **sole** search orchestration entry point called by ``ui/``:
* Chains preprocessing, model execution (Boolean, Slides-Exact TF-IDF, BM25),
  optional typo recovery, wallet readiness blending (``beta=0.0`` -> pure IR),
  metadata filtering, result limiting, and snippet generation.
* Orchestrates Rocchio relevance feedback via ``build_query_vector`` ->
  ``rocchio_refine`` -> ``search_tfidf_vector``.
* Provides Unicode-safe, Arabic-normalization-aware ``highlight_spans`` and
  ``build_snippet`` helpers that never split combining marks or surrogates.
* Exposes paired ``trace_run_query`` and ``trace_refine_with_feedback``
  generators (Decision D3).

Layer boundary: imports only Python standard library modules, ``core.*``,
and sibling ``retrieval.*`` modules (zero ``PySide6``/``pyqtgraph``).
"""

from __future__ import annotations

import dataclasses
import re
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Literal

from core.models import (
    InvertedIndexProtocol,
    ProcedureDoc,
    SearchResult,
    TraceStep,
)
from core.preprocessing import normalize_arabic, preprocess_text
from retrieval.boolean_search import boolean_search
from retrieval.ranked_search import (
    build_query_vector,
    search_bm25,
    search_tfidf,
    search_tfidf_vector,
)
from retrieval.rocchio import rocchio_refine
from retrieval.wallet_ranker import apply_wallet_ranking

__all__ = [
    "SearchFilters",
    "run_query",
    "trace_run_query",
    "refine_with_feedback",
    "trace_refine_with_feedback",
    "filter_results",
    "build_snippet",
    "highlight_spans",
    "split_channel",
    "suggest_query_correction",
]

_VALID_MODELS: frozenset[str] = frozenset({"boolean", "tfidf", "bm25"})
_WORD_TOKEN_RE = re.compile(r"[0-9A-Za-z\u0621-\u064A]+")


@dataclass(frozen=True)
class SearchFilters:
    """Metadata filter specification applied after retrieval and re-ranking."""

    authorities: frozenset[str] = frozenset()
    channels: frozenset[str] = frozenset()
    max_days: int | None = None


# --------------------------------------------------------------------------- #
# Internal Unicode, typo-recovery & metadata helpers
# --------------------------------------------------------------------------- #
def _is_combining_or_diacritic(ch: str) -> bool:
    """Return True if ``ch`` is a Unicode combining mark or Arabic diacritic."""
    code = ord(ch)
    return (
        unicodedata.category(ch).startswith("M")
        or (0x064B <= code <= 0x065F)
        or code == 0x0670
    )


def _is_low_surrogate(ch: str) -> bool:
    code = ord(ch)
    return 0xDC00 <= code <= 0xDFFF


def _is_continuation_char(ch: str) -> bool:
    """Characters that must stay attached to their preceding base character."""
    return _is_combining_or_diacritic(ch) or _is_low_surrogate(ch)


def _build_norm_index_map(text: str) -> tuple[str, list[int], list[int]]:
    """Map normalized character indices back to original ``[start, end)`` clusters.

    Each base character plus any immediately following combining marks /
    diacritics is grouped as one atomic cluster so highlight spans never split
    combining sequences and always map accurately back to ``text``.
    """
    norm_chars: list[str] = []
    orig_starts: list[int] = []
    orig_ends: list[int] = []

    n = len(text)
    i = 0
    while i < n:
        j = i + 1
        while j < n and _is_continuation_char(text[j]):
            j += 1
        piece = normalize_arabic(text[i:j])
        for ch in piece:
            norm_chars.append(ch)
            orig_starts.append(i)
            orig_ends.append(j)
        i = j

    return "".join(norm_chars), orig_starts, orig_ends


def _levenshtein_bounded(a: str, b: str, max_distance: int) -> int:
    """Compute Levenshtein edit distance, returning ``max_distance + 1`` early if exceeded."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if abs(la - lb) > max_distance:
        return max_distance + 1
    if la == 0:
        return lb
    if lb == 0:
        return la

    # Ensure b is the shorter string for minimal memory footprint
    if la < lb:
        a, b = b, a
        la, lb = lb, la

    prev = list(range(lb + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * lb
        row_min = i
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            val = min(
                prev[j] + 1,      # deletion
                curr[j - 1] + 1,  # insertion
                prev[j - 1] + cost,  # substitution
            )
            curr[j] = val
            if val < row_min:
                row_min = val
        if row_min > max_distance:
            return max_distance + 1
        prev = curr

    return prev[lb]


def _suggest_vocab_term(
    token: str,
    vocabulary: set[str],
    index: InvertedIndexProtocol,
    *,
    max_distance: int = 2,
) -> str | None:
    """Find the closest vocabulary term within ``max_distance`` edits (deterministic)."""
    if not token or not vocabulary:
        return None
    if token in vocabulary:
        return token

    norm_tok = normalize_arabic(token)
    best_term: str | None = None
    best_key: tuple[int, int, str] | None = None

    for cand in vocabulary:
        norm_cand = normalize_arabic(cand)
        dist = _levenshtein_bounded(norm_tok, norm_cand, max_distance)
        if dist <= max_distance:
            # Prefer smallest edit distance, then higher DF, then ascending term
            key = (dist, -index.df(cand), cand)
            if best_key is None or key < best_key:
                best_key = key
                best_term = cand

    return best_term


_LATIN_ONLY_RE = re.compile(r"[A-Za-z]+")
_ARABIC_ONLY_RE = re.compile(r"[\u0621-\u064A]+")


def _attempt_typo_correction(
    query: str,
    index: InvertedIndexProtocol,
    *,
    use_stemmer: bool,
    max_distance: int = 2,
) -> tuple[str | None, dict[str, str]]:
    """Script-aware vocabulary typo recovery.

    Latin tokens are only ever corrected against Latin vocabulary terms and Arabic
    tokens only against Arabic terms, so an English typo (``pasport``) can never be
    "corrected" into an unrelated Arabic word.  Query operators are left untouched.
    """
    vocab = index.vocabulary()
    if not vocab:
        return None, {}

    latin_vocab = {t for t in vocab if _LATIN_ONLY_RE.fullmatch(t)}
    arabic_vocab = {t for t in vocab if _ARABIC_ONLY_RE.fullmatch(t)}
    operators = {"AND", "OR", "NOT"}

    replacements: dict[str, str] = {}
    corrected_terms: list[str] = []
    for tok in _WORD_TOKEN_RE.findall(normalize_arabic(query)):
        if tok.upper() in operators or tok.isdigit() or len(tok) < 4:
            corrected_terms.append(tok)
            continue
        if _LATIN_ONLY_RE.fullmatch(tok):
            pool, probe = latin_vocab, tok.lower()
        elif _ARABIC_ONLY_RE.fullmatch(tok):
            pool, probe = arabic_vocab, tok
        else:
            corrected_terms.append(tok)
            continue
        if probe in vocab:
            corrected_terms.append(tok)
            continue
        processed_terms = [
            term
            for term, _weight in preprocess_text(
                probe,
                use_stemmer=use_stemmer,
                expand_synonyms=False,
                is_query=True,
            )
            if term
        ]
        # Skip stopwords (empty output) and tokens whose analyzed/stemmed form exists in the index.
        if not processed_terms or any(term in vocab for term in processed_terms):
            corrected_terms.append(tok)
            continue
        suggestion = _suggest_vocab_term(
            probe, pool, index, max_distance=min(max_distance, max(1, len(probe) // 3))
        )
        if suggestion is not None and suggestion != probe:
            replacements[tok] = suggestion
            corrected_terms.append(suggestion)
        else:
            corrected_terms.append(tok)

    if not replacements:
        return None, {}
    return " ".join(corrected_terms), replacements


def _populate_readiness_pure_ir(
    results: list[SearchResult],
    owned_doc_ids: set[str],
) -> list[SearchResult]:
    """Attach owned/missing doc lists and readiness ratio without altering Pure IR scores/order."""
    enriched: list[SearchResult] = []
    for res in results:
        seen: set[str] = set()
        unique_req: list[str] = []
        for req_id in res.doc.required_doc_ids:
            if req_id not in seen:
                seen.add(req_id)
                unique_req.append(req_id)

        if not unique_req:
            owned_list: list[str] = []
            missing_list: list[str] = []
            readiness = 1.0
        else:
            owned_list = [d for d in unique_req if d in owned_doc_ids]
            missing_list = [d for d in unique_req if d not in owned_doc_ids]
            readiness = len(owned_list) / len(unique_req)

        enriched.append(
            dataclasses.replace(
                res,
                readiness_score=readiness,
                final_score=res.ir_score,
                owned_doc_ids=owned_list,
                missing_doc_ids=missing_list,
            )
        )
    return enriched


def _attach_snippets(
    results: list[SearchResult],
    fallback_terms: list[str],
    *,
    width: int = 140,
) -> list[SearchResult]:
    """Populate ``snippet`` on every ``SearchResult`` using matched + query terms."""
    out: list[SearchResult] = []
    for res in results:
        combined_terms: list[str] = []
        seen: set[str] = set()
        for t in (*res.matched_terms, *fallback_terms):
            if t and t not in seen:
                seen.add(t)
                combined_terms.append(t)
        snippet = build_snippet(res.doc, combined_terms, width=width)
        out.append(dataclasses.replace(res, snippet=snippet))
    return out


# --------------------------------------------------------------------------- #
# Public Filtering, Highlighting & Snippet Helpers
# --------------------------------------------------------------------------- #
def split_channel(channel: str) -> frozenset[str]:
    """Split a compound channel (``"In-Person / Digital Egypt"``) into its components."""
    return frozenset(
        part.strip() for part in str(channel or "").split("/") if part.strip()
    )


def suggest_query_correction(
    query: str,
    index: InvertedIndexProtocol,
    *,
    use_stemmer: bool = True,
) -> tuple[str | None, dict[str, str]]:
    """Public, script-aware typo suggestion: ``(corrected_query, replacements)``."""
    return _attempt_typo_correction(query, index, use_stemmer=use_stemmer)


def filter_results(
    results: list[SearchResult],
    filters: SearchFilters,
) -> list[SearchResult]:
    """Filter ``results`` by authority set, channel set, and ``max_days``.

    Empty / unset filters return a shallow copy of ``results`` in unchanged order.
    """
    if not results:
        return []
    if filters is None or (
        not filters.authorities
        and not filters.channels
        and filters.max_days is None
    ):
        return list(results)

    norm_authorities = {
        normalize_arabic(a).strip() for a in filters.authorities if str(a).strip()
    }
    selected_channel_sets = [
        split_channel(c) for c in filters.channels if str(c).strip()
    ]
    selected_channel_sets = [c for c in selected_channel_sets if c]

    filtered: list[SearchResult] = []
    for res in results:
        doc = res.doc

        if norm_authorities:
            doc_auth = normalize_arabic(doc.authority).strip()
            if doc.authority not in filters.authorities and doc_auth not in norm_authorities:
                continue

        if selected_channel_sets:
            doc_parts = split_channel(doc.channel)
            # A selection matches when ALL of its components are present on the doc,
            # regardless of the order stored in the data ("A / B" == "B / A").
            if not any(sel <= doc_parts for sel in selected_channel_sets):
                continue

        if filters.max_days is not None and doc.processing_days > filters.max_days:
            continue

        filtered.append(res)

    return filtered


def highlight_spans(text: str, terms: list[str]) -> list[tuple[int, int]]:
    """Return sorted, non-overlapping ``(start, end)`` spans on ``text`` for ``terms``.

    Matching is Arabic-normalization-aware (handles diacritics, tatweel,
    Alef/Ya/Ta-Marbuta unification, and ASCII case folding), returns exact
    indices into the original ``text``, and never splits a combining character
    or surrogate sequence.
    """
    if not text or not terms:
        return []

    norm_str, orig_starts, orig_ends = _build_norm_index_map(text)
    if not norm_str:
        return []

    raw_spans: list[tuple[int, int]] = []
    seen_terms: set[str] = set()

    for term in terms:
        nt = normalize_arabic(str(term)).strip()
        if not nt or nt in seen_terms:
            continue
        seen_terms.add(nt)

        if nt.isascii():
            if len(nt) >= 3:
                pattern = re.compile(
                    rf"(?<![0-9a-z]){re.escape(nt)}(?:s|es|ed|ing)?(?![0-9a-z])"
                )
            else:
                pattern = re.compile(rf"(?<![0-9a-z]){re.escape(nt)}(?![0-9a-z])")
        else:
            if len(nt) < 3:
                pattern = re.compile(
                    rf"(?<![0-9a-z\u0621-\u064a]){re.escape(nt)}(?![0-9a-z\u0621-\u064a])"
                )
            else:
                pattern = re.compile(re.escape(nt))

        for match in pattern.finditer(norm_str):
            s_idx = orig_starts[match.start()]
            e_idx = orig_ends[match.end() - 1]
            if 0 <= s_idx < e_idx <= len(text):
                raw_spans.append((s_idx, e_idx))

    if not raw_spans:
        return []

    raw_spans.sort()
    merged: list[tuple[int, int]] = [raw_spans[0]]
    for start, end in raw_spans[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))

    return merged


def _safe_slice_bounds(text: str, start: int, end: int) -> tuple[int, int]:
    """Clamp ``[start, end)`` so neither boundary splits a combining/surrogate sequence."""
    n = len(text)
    s = max(0, min(start, n))
    e = max(s, min(end, n))

    # Move start left past any combining mark or low surrogate
    while s > 0 and s < n and _is_continuation_char(text[s]):
        s -= 1

    # Move end right to include all trailing combining marks of the last kept char
    while e < n and _is_continuation_char(text[e]):
        e += 1

    return s, e


def _doc_snippet_source(doc: ProcedureDoc) -> str:
    """Assemble readable, deduplicated procedure text for snippet extraction."""
    segments: list[str] = []
    if doc.title_ar:
        segments.append(doc.title_ar.strip())
    if doc.authority:
        segments.append(doc.authority.strip())
    if doc.steps:
        joined_steps = " — ".join(s.strip() for s in doc.steps if s and s.strip())
        if joined_steps:
            segments.append(joined_steps)
    if doc.fees_and_time:
        segments.append(doc.fees_and_time.strip())
    if doc.legal_basis:
        segments.append(doc.legal_basis.strip())
    if doc.title_en:
        segments.append(doc.title_en.strip())
    return " | ".join(seg for seg in segments if seg)


def build_snippet(
    doc: ProcedureDoc,
    terms: list[str],
    width: int = 140,
) -> str:
    """Build a concise, Unicode-safe procedure snippet centered around ``terms``."""
    if width <= 0:
        return ""

    full_text = _doc_snippet_source(doc)
    if not full_text:
        return ""

    if len(full_text) <= width:
        return full_text

    spans = highlight_spans(full_text, terms)
    if spans:
        first_start, first_end = spans[0]
        lead_context = max(0, width // 4)
        win_start = max(0, first_start - lead_context)
        win_end = min(len(full_text), win_start + width)
        if win_end == len(full_text):
            win_start = max(0, len(full_text) - width)
        if first_end > win_end:
            win_end = min(len(full_text), first_end)
    else:
        win_start = 0
        win_end = min(len(full_text), width)

    # Snap to word boundaries when doing so does not drop the matched span
    if win_start > 0:
        next_space = full_text.find(" ", win_start)
        if next_space != -1 and next_space + 1 < win_end:
            if not spans or next_space + 1 <= spans[0][0]:
                win_start = next_space + 1

    if win_end < len(full_text):
        last_space = full_text.rfind(" ", win_start, win_end)
        if last_space != -1 and last_space > win_start:
            if not spans or last_space >= spans[0][1]:
                win_end = last_space

    safe_start, safe_end = _safe_slice_bounds(full_text, win_start, win_end)
    snippet = full_text[safe_start:safe_end].strip()

    prefix = "…" if safe_start > 0 else ""
    suffix = "…" if safe_end < len(full_text) else ""
    return f"{prefix}{snippet}{suffix}"


# --------------------------------------------------------------------------- #
# Core Search Orchestration (Two-Function Pattern — D3)
# --------------------------------------------------------------------------- #
def _iter_run_query(
    query: str,
    index: InvertedIndexProtocol,
    docs_by_id: dict[str, ProcedureDoc],
    *,
    model: Literal["boolean", "tfidf", "bm25"] = "bm25",
    owned_doc_ids: set[str] = frozenset(),  # type: ignore[assignment]
    beta: float = 0.0,
    filters: SearchFilters | None = None,
    use_stemmer: bool = True,
    limit: int = 50,
) -> Iterator[tuple[TraceStep, list[SearchResult] | None]]:
    """Shared deterministic pipeline for ``run_query`` and ``trace_run_query``."""
    if model not in _VALID_MODELS:
        raise ValueError(f"Unsupported retrieval model: {model!r}")

    step_idx = 0
    if not isinstance(query, str) or not query.strip() or limit <= 0 or not docs_by_id:
        yield (
            TraceStep(
                step_index=step_idx,
                stage="preprocess",
                description="Empty query, non-positive limit, or empty corpus; returning no results.",
                payload={"raw_query": query, "model": model, "tokens": []},
            ),
            None,
        )
        step_idx += 1
        yield (
            TraceStep(
                step_index=step_idx,
                stage="done",
                description="Completed query orchestration with 0 result(s).",
                payload={"total_results": 0, "doc_ids": [], "model": model},
            ),
            [],
        )
        return

    # Stage 0: Preprocess preview (for trace visibility and snippet terms)
    preprocessed_pairs = preprocess_text(
        query,
        use_stemmer=use_stemmer,
        expand_synonyms=(model != "boolean"),
        is_query=True,
    )
    query_terms = [tok for tok, _w in preprocessed_pairs if tok]
    raw_snippet_terms = _WORD_TOKEN_RE.findall(normalize_arabic(query))

    yield (
        TraceStep(
            step_index=step_idx,
            stage="preprocess",
            description=(
                f"Prepared query for model '{model}' with {len(query_terms)} processed term(s)."
            ),
            payload={
                "raw_query": query,
                "model": model,
                "use_stemmer": use_stemmer,
                "processed_terms": query_terms,
            },
        ),
        None,
    )
    step_idx += 1

    # Stage 1: Model execution
    if model == "boolean":
        results = boolean_search(query, index, docs_by_id, use_stemmer=use_stemmer)
    elif model == "tfidf":
        results = search_tfidf(
            query,
            index,
            docs_by_id,
            use_stemmer=use_stemmer,
            expand_synonyms=True,
            limit=None,
        )
    else:
        results = search_bm25(
            query,
            index,
            docs_by_id,
            use_stemmer=use_stemmer,
            expand_synonyms=True,
            limit=None,
        )

    yield (
        TraceStep(
            step_index=step_idx,
            stage="retrieve",
            description=f"Executed '{model}' retrieval: {len(results)} candidate(s) matched.",
            payload={
                "model": model,
                "candidate_count": len(results),
                "doc_ids": [r.doc.doc_id for r in results],
            },
        ),
        None,
    )
    step_idx += 1

    # Stage 2: Typo recovery fallback for ranked models when initial pass returns 0 hits
    typo_replacements: dict[str, str] = {}
    corrected_query: str | None = None
    if model in {"tfidf", "bm25"} and not results:
        corrected_query, typo_replacements = _attempt_typo_correction(
            query,
            index,
            use_stemmer=use_stemmer,
            max_distance=2,
        )
        if corrected_query:
            if model == "tfidf":
                results = search_tfidf(
                    corrected_query,
                    index,
                    docs_by_id,
                    use_stemmer=use_stemmer,
                    expand_synonyms=True,
                    limit=None,
                )
            else:
                results = search_bm25(
                    corrected_query,
                    index,
                    docs_by_id,
                    use_stemmer=use_stemmer,
                    expand_synonyms=True,
                    limit=None,
                )
            query_terms.extend(typo_replacements.values())

    yield (
        TraceStep(
            step_index=step_idx,
            stage="typo_fallback",
            description=(
                f"Applied typo correction {typo_replacements} -> {len(results)} result(s)."
                if typo_replacements
                else "No typo correction needed or applicable."
            ),
            payload={
                "applied": bool(typo_replacements),
                "replacements": dict(typo_replacements),
                "corrected_query": corrected_query,
                "candidate_count": len(results),
            },
        ),
        None,
    )
    step_idx += 1

    # Stage 3: Wallet readiness blend (beta == 0.0 -> Pure IR order & scores preserved)
    owned_set = set(owned_doc_ids) if owned_doc_ids else set()
    if beta > 0.0:
        alpha = max(0.0, 1.0 - beta)
        results = apply_wallet_ranking(results, owned_set, alpha=alpha, beta=beta)
        wallet_desc = (
            f"Re-ranked {len(results)} result(s) with wallet blend "
            f"(alpha={alpha:.2f}, beta={beta:.2f}, owned={len(owned_set)})."
        )
    else:
        results = _populate_readiness_pure_ir(results, owned_set)
        wallet_desc = (
            f"Pure IR mode (beta=0.0): preserved retrieval order across {len(results)} result(s)."
        )

    yield (
        TraceStep(
            step_index=step_idx,
            stage="wallet_blend",
            description=wallet_desc,
            payload={
                "beta": beta,
                "owned_count": len(owned_set),
                "doc_ids": [r.doc.doc_id for r in results],
            },
        ),
        None,
    )
    step_idx += 1

    # Stage 4: Metadata filters
    pre_filter_count = len(results)
    if filters is not None:
        results = filter_results(results, filters)

    yield (
        TraceStep(
            step_index=step_idx,
            stage="filter",
            description=(
                f"Applied metadata filters: {pre_filter_count} -> {len(results)} result(s)."
            ),
            payload={
                "before_count": pre_filter_count,
                "after_count": len(results),
                "authorities": sorted(filters.authorities) if filters else [],
                "channels": sorted(filters.channels) if filters else [],
                "max_days": filters.max_days if filters else None,
            },
        ),
        None,
    )
    step_idx += 1

    # Stage 5: Limit & snippet generation
    results = results[:limit]
    fallback_snippet_terms = list(dict.fromkeys([*query_terms, *raw_snippet_terms]))
    results = _attach_snippets(results, fallback_snippet_terms)

    yield (
        TraceStep(
            step_index=step_idx,
            stage="done",
            description=(
                f"Completed query orchestration: returning {len(results)} result(s) (limit={limit})."
            ),
            payload={
                "total_results": len(results),
                "limit": limit,
                "doc_ids": [r.doc.doc_id for r in results],
                "model": model,
                "typo_corrected": bool(typo_replacements),
            },
        ),
        results,
    )


def run_query(
    query: str,
    index: InvertedIndexProtocol,
    docs_by_id: dict[str, ProcedureDoc],
    *,
    model: Literal["boolean", "tfidf", "bm25"] = "bm25",
    owned_doc_ids: set[str] = frozenset(),  # type: ignore[assignment]
    beta: float = 0.0,
    filters: SearchFilters | None = None,
    use_stemmer: bool = True,
    limit: int = 50,
) -> list[SearchResult]:
    """Run the full MaslahaFinder search pipeline and return ranked ``SearchResult``s."""
    final_results: list[SearchResult] = []
    for _step, results in _iter_run_query(
        query,
        index,
        docs_by_id,
        model=model,
        owned_doc_ids=owned_doc_ids,
        beta=beta,
        filters=filters,
        use_stemmer=use_stemmer,
        limit=limit,
    ):
        if results is not None:
            final_results = results
    return final_results


def trace_run_query(
    query: str,
    index: InvertedIndexProtocol,
    docs_by_id: dict[str, ProcedureDoc],
    *,
    model: Literal["boolean", "tfidf", "bm25"] = "bm25",
    owned_doc_ids: set[str] = frozenset(),  # type: ignore[assignment]
    beta: float = 0.0,
    filters: SearchFilters | None = None,
    use_stemmer: bool = True,
    limit: int = 50,
) -> Iterator[TraceStep]:
    """Yield step-by-step ``TraceStep`` snapshots for ``run_query`` (D3)."""
    for step, _results in _iter_run_query(
        query,
        index,
        docs_by_id,
        model=model,
        owned_doc_ids=owned_doc_ids,
        beta=beta,
        filters=filters,
        use_stemmer=use_stemmer,
        limit=limit,
    ):
        yield step


# --------------------------------------------------------------------------- #
# Rocchio Relevance Feedback Orchestration (Two-Function Pattern — D3)
# --------------------------------------------------------------------------- #
def _iter_refine_with_feedback(
    query: str,
    index: InvertedIndexProtocol,
    docs_by_id: dict[str, ProcedureDoc],
    relevant_doc_ids: list[str],
    non_relevant_doc_ids: list[str],
    *,
    use_stemmer: bool = True,
    alpha: float = 1.0,
    beta: float = 0.75,
    gamma: float = 0.25,
    top_terms: int = 8,
    limit: int = 50,
) -> Iterator[tuple[TraceStep, tuple[list[SearchResult], dict[str, tuple[float, float]]] | None]]:
    """Shared deterministic pipeline for ``refine_with_feedback`` and its trace."""
    step_idx = 0

    q0 = build_query_vector(
        query,
        index,
        use_stemmer=use_stemmer,
        expand_synonyms=True,
    )
    yield (
        TraceStep(
            step_index=step_idx,
            stage="build_query_vector",
            description=(
                f"Built initial TF-IDF query vector with {len(q0)} term(s)."
            ),
            payload={
                "raw_query": query,
                "use_stemmer": use_stemmer,
                "query_vector": dict(q0),
            },
        ),
        None,
    )
    step_idx += 1

    q_refined, delta = rocchio_refine(
        q0,
        relevant_doc_ids,
        non_relevant_doc_ids,
        index,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        top_terms=top_terms,
    )
    yield (
        TraceStep(
            step_index=step_idx,
            stage="rocchio_refine",
            description=(
                f"Applied Rocchio feedback (alpha={alpha}, beta={beta}, gamma={gamma}) -> "
                f"{len(q_refined)} refined term(s)."
            ),
            payload={
                "relevant_doc_ids": list(relevant_doc_ids),
                "non_relevant_doc_ids": list(non_relevant_doc_ids),
                "refined_vector": dict(q_refined),
                "delta": {t: [old, new] for t, (old, new) in delta.items()},
            },
        ),
        None,
    )
    step_idx += 1

    if limit <= 0 or not docs_by_id:
        results: list[SearchResult] = []
    else:
        results = search_tfidf_vector(q_refined, index, docs_by_id, limit=limit)
        fallback_terms = list(q_refined.keys()) or _WORD_TOKEN_RE.findall(normalize_arabic(query))
        results = _attach_snippets(results, fallback_terms)

    yield (
        TraceStep(
            step_index=step_idx,
            stage="search_tfidf_vector",
            description=(
                f"Re-ranked corpus with refined query vector: {len(results)} result(s)."
            ),
            payload={
                "total_results": len(results),
                "doc_ids": [r.doc.doc_id for r in results],
                "scores": [
                    {"doc_id": r.doc.doc_id, "ir_score": r.ir_score}
                    for r in results
                ],
            },
        ),
        (results, delta),
    )


def refine_with_feedback(
    query: str,
    index: InvertedIndexProtocol,
    docs_by_id: dict[str, ProcedureDoc],
    relevant_doc_ids: list[str],
    non_relevant_doc_ids: list[str],
    *,
    use_stemmer: bool = True,
    alpha: float = 1.0,
    beta: float = 0.75,
    gamma: float = 0.25,
    top_terms: int = 8,
    limit: int = 50,
) -> tuple[list[SearchResult], dict[str, tuple[float, float]]]:
    """Refine ``query`` with Rocchio feedback and return ``(results, delta_map)``."""
    output: tuple[list[SearchResult], dict[str, tuple[float, float]]] = ([], {})
    for _step, payload in _iter_refine_with_feedback(
        query,
        index,
        docs_by_id,
        relevant_doc_ids,
        non_relevant_doc_ids,
        use_stemmer=use_stemmer,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        top_terms=top_terms,
        limit=limit,
    ):
        if payload is not None:
            output = payload
    return output


def trace_refine_with_feedback(
    query: str,
    index: InvertedIndexProtocol,
    docs_by_id: dict[str, ProcedureDoc],
    relevant_doc_ids: list[str],
    non_relevant_doc_ids: list[str],
    *,
    use_stemmer: bool = True,
    alpha: float = 1.0,
    beta: float = 0.75,
    gamma: float = 0.25,
    top_terms: int = 8,
    limit: int = 50,
) -> Iterator[TraceStep]:
    """Yield step-by-step ``TraceStep`` snapshots for ``refine_with_feedback`` (D3)."""
    for step, _payload in _iter_refine_with_feedback(
        query,
        index,
        docs_by_id,
        relevant_doc_ids,
        non_relevant_doc_ids,
        use_stemmer=use_stemmer,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        top_terms=top_terms,
        limit=limit,
    ):
        yield step