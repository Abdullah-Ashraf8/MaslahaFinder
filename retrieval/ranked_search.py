"""Slides-exact TF-IDF cosine and field-weighted BM25 retrieval (Issue #8).

Implements binding decisions D1, D2, D3, D5, D8, and D11:
* Base-10 logarithms (``math.log10``) for TF-IDF term weights and IDF.
* Field boosts applied inside the logarithm via ``index.weighted_tf(term, doc_id)``.
* Field-weighted BM25 using ``weighted_tf``, ``doc_length`` (``dl_w``),
  ``stats.avg_doc_length`` (``avgdl_w``), and strictly positive shifted natural-log IDF.
* Deterministic tie-breaking by ``(-score, doc_id)`` and zero-division guards.
* Paired ``trace_search_tfidf`` and ``trace_search_bm25`` step generators.

Layer boundary: imports only Python standard library modules and ``core.*``.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import Any

from core.models import (
    InvertedIndexProtocol,
    ProcedureDoc,
    SearchResult,
    TermScoreDetail,
    TraceStep,
)
from core.preprocessing import preprocess_text

__all__ = [
    "build_query_vector",
    "search_tfidf",
    "search_tfidf_vector",
    "search_bm25",
    "trace_search_tfidf",
    "trace_search_bm25",
]


def _aggregate_query_terms(
    query: str,
    *,
    use_stemmer: bool,
    expand_synonyms: bool,
) -> tuple[list[tuple[str, float]], dict[str, int], dict[str, float]]:
    """Preprocess ``query`` and aggregate raw counts and max expansion weights."""
    if not isinstance(query, str) or not query.strip():
        return [], {}, {}

    raw_pairs = preprocess_text(
        query,
        use_stemmer=use_stemmer,
        expand_synonyms=expand_synonyms,
        is_query=True,
    )
    term_counts: dict[str, int] = {}
    expansion_weights: dict[str, float] = {}

    for term, weight in raw_pairs:
        if not term:
            continue
        term_counts[term] = term_counts.get(term, 0) + 1
        prev_w = expansion_weights.get(term, 0.0)
        if weight > prev_w:
            expansion_weights[term] = float(weight)

    return raw_pairs, term_counts, expansion_weights


def build_query_vector(
    query: str,
    index: InvertedIndexProtocol,
    *,
    use_stemmer: bool = True,
    expand_synonyms: bool = True,
) -> dict[str, float]:
    """Build a Slides-exact TF-IDF query vector ``{term: weight}`` (D2, D5, D8).

    Formula:
        ``w(t, q) = (1 + log10(tf_q)) * idf(t) * expansion_weight``
    where ``idf(t) = log10(N / df)`` (``0.0`` if ``df == 0`` or ``df == N``).
    Terms with non-positive weights (e.g., OOV or ``df == N``) are omitted so
    zero-information queries yield an empty vector with norm ``0.0``.
    """
    _raw_pairs, term_counts, expansion_weights = _aggregate_query_terms(
        query,
        use_stemmer=use_stemmer,
        expand_synonyms=expand_synonyms,
    )
    if not term_counts or index.stats.num_docs <= 0:
        return {}

    query_vector: dict[str, float] = {}
    for term, tf_q in term_counts.items():
        if tf_q <= 0:
            continue
        idf_val = index.idf(term)
        if idf_val <= 0.0:
            continue
        exp_w = expansion_weights.get(term, 1.0)
        weight = (1.0 + math.log10(tf_q)) * idf_val * exp_w
        if weight > 0.0 and math.isfinite(weight):
            query_vector[term] = weight

    return query_vector


def _score_tfidf_vector_core(
    query_vector: dict[str, float],
    index: InvertedIndexProtocol,
    docs_by_id: dict[str, ProcedureDoc],
    *,
    expansion_weights: dict[str, float] | None = None,
    limit: int | None = None,
) -> tuple[list[SearchResult], float, dict[str, dict[str, Any]]]:
    """Score candidate documents against ``query_vector`` using TF-IDF cosine."""
    if limit is not None and limit <= 0:
        return [], 0.0, {}

    if not query_vector or index.stats.num_docs <= 0 or not docs_by_id:
        return [], 0.0, {}

    active_q: dict[str, float] = {
        term: float(w)
        for term, w in query_vector.items()
        if w > 0.0 and math.isfinite(w)
    }
    if not active_q:
        return [], 0.0, {}

    q_norm = math.sqrt(sum(w * w for w in active_q.values()))
    if q_norm <= 0.0 or not math.isfinite(q_norm):
        return [], 0.0, {}

    # Gather candidate documents and postings for active query terms
    doc_postings: dict[str, dict[str, Any]] = {}
    for term in active_q:
        for posting in index.postings(term):
            if posting.doc_id in docs_by_id:
                doc_postings.setdefault(posting.doc_id, {})[term] = posting

    results: list[SearchResult] = []
    debug_docs: dict[str, dict[str, Any]] = {}

    for doc_id, matched_postings in doc_postings.items():
        doc = docs_by_id.get(doc_id)
        if doc is None:
            continue

        d_norm = index.doc_norm(doc_id)
        if d_norm <= 0.0 or not math.isfinite(d_norm):
            continue

        denom = q_norm * d_norm
        if denom <= 0.0:
            continue

        details: list[TermScoreDetail] = []
        total_score = 0.0

        for term, q_weight in active_q.items():
            posting = matched_postings.get(term)
            if posting is None:
                continue

            w_tf = index.weighted_tf(term, doc_id)
            if w_tf <= 0.0:
                continue

            doc_weight = 1.0 + math.log10(w_tf)
            term_contrib = (q_weight * doc_weight) / denom
            if not math.isfinite(term_contrib) or term_contrib <= 0.0:
                continue

            total_score += term_contrib

            exp_w = (
                expansion_weights.get(term, 1.0)
                if expansion_weights is not None
                else 1.0
            )
            field_contribs = {
                field_name: index.field_boosts.get(field_name, 1.0) * count
                for field_name, count in posting.field_tfs.items()
            }
            details.append(
                TermScoreDetail(
                    term=term,
                    is_synonym=(exp_w < 1.0),
                    expansion_weight=exp_w,
                    tf=posting.tf,
                    df=index.df(term),
                    idf=index.idf(term),
                    field_contributions=field_contribs,
                    term_score=term_contrib,
                )
            )

        if total_score <= 0.0 or not math.isfinite(total_score):
            continue

        details.sort(key=lambda d: (-d.term_score, d.term))
        results.append(
            SearchResult(
                doc=doc,
                ir_score=total_score,
                readiness_score=0.0,
                final_score=total_score,
                matched_terms=[d.term for d in details],
                owned_doc_ids=[],
                missing_doc_ids=[],
                term_details=details,
                snippet="",
            )
        )
        debug_docs[doc_id] = {
            "doc_norm": d_norm,
            "cosine_score": total_score,
            "matched_terms": [d.term for d in details],
        }

    results.sort(key=lambda r: (-r.ir_score, r.doc.doc_id))
    if limit is not None:
        results = results[:limit]

    return results, q_norm, debug_docs


def search_tfidf_vector(
    query_vector: dict[str, float],
    index: InvertedIndexProtocol,
    docs_by_id: dict[str, ProcedureDoc],
    *,
    limit: int | None = None,
) -> list[SearchResult]:
    """Rank documents against a pre-built ``query_vector`` using TF-IDF cosine."""
    results, _q_norm, _debug = _score_tfidf_vector_core(
        query_vector,
        index,
        docs_by_id,
        expansion_weights=None,
        limit=limit,
    )
    return results


def _iter_tfidf_execution(
    query: str,
    index: InvertedIndexProtocol,
    docs_by_id: dict[str, ProcedureDoc],
    *,
    use_stemmer: bool = True,
    expand_synonyms: bool = True,
    limit: int | None = None,
) -> Iterator[tuple[TraceStep, list[SearchResult] | None]]:
    """Shared deterministic execution core for ``search_tfidf`` and ``trace_search_tfidf``."""
    step_idx = 0
    raw_pairs, term_counts, expansion_weights = _aggregate_query_terms(
        query,
        use_stemmer=use_stemmer,
        expand_synonyms=expand_synonyms,
    )

    yield (
        TraceStep(
            step_index=step_idx,
            stage="preprocess_query",
            description=(
                f"Preprocessed query into {len(raw_pairs)} token(s) "
                f"({len(term_counts)} unique term(s))."
            ),
            payload={
                "raw_query": query,
                "use_stemmer": use_stemmer,
                "expand_synonyms": expand_synonyms,
                "tokens": [{"term": t, "weight": w} for t, w in raw_pairs],
                "term_counts": dict(term_counts),
            },
        ),
        None,
    )
    step_idx += 1

    query_vector = build_query_vector(
        query,
        index,
        use_stemmer=use_stemmer,
        expand_synonyms=expand_synonyms,
    )
    q_norm = math.sqrt(sum(w * w for w in query_vector.values())) if query_vector else 0.0

    yield (
        TraceStep(
            step_index=step_idx,
            stage="build_query_vector",
            description=(
                f"Constructed TF-IDF query vector with {len(query_vector)} non-zero term(s) "
                f"and L2 norm {q_norm:.6f}."
            ),
            payload={
                "query_vector": dict(query_vector),
                "query_norm": q_norm,
                "num_docs": index.stats.num_docs,
            },
        ),
        None,
    )
    step_idx += 1

    results, _computed_norm, debug_docs = _score_tfidf_vector_core(
        query_vector,
        index,
        docs_by_id,
        expansion_weights=expansion_weights,
        limit=limit,
    )

    yield (
        TraceStep(
            step_index=step_idx,
            stage="score_candidates",
            description=(
                f"Evaluated TF-IDF cosine similarity across {len(debug_docs)} candidate document(s)."
            ),
            payload={
                "candidates": debug_docs,
            },
        ),
        None,
    )
    step_idx += 1

    yield (
        TraceStep(
            step_index=step_idx,
            stage="rank_results",
            description=(
                f"Sorted {len(results)} result(s) by (-ir_score, doc_id)."
            ),
            payload={
                "ranked_results": [
                    {"doc_id": r.doc.doc_id, "ir_score": r.ir_score}
                    for r in results
                ],
                "total_results": len(results),
            },
        ),
        results,
    )


def search_tfidf(
    query: str,
    index: InvertedIndexProtocol,
    docs_by_id: dict[str, ProcedureDoc],
    *,
    use_stemmer: bool = True,
    expand_synonyms: bool = True,
    limit: int | None = None,
) -> list[SearchResult]:
    """Rank documents using Slides-exact TF-IDF cosine similarity (D1, D2, D5, D11)."""
    final_results: list[SearchResult] = []
    for _step, results in _iter_tfidf_execution(
        query,
        index,
        docs_by_id,
        use_stemmer=use_stemmer,
        expand_synonyms=expand_synonyms,
        limit=limit,
    ):
        if results is not None:
            final_results = results
    return final_results


def trace_search_tfidf(
    query: str,
    index: InvertedIndexProtocol,
    docs_by_id: dict[str, ProcedureDoc],
    *,
    use_stemmer: bool = True,
    expand_synonyms: bool = True,
    limit: int | None = None,
) -> Iterator[TraceStep]:
    """Yield step-by-step ``TraceStep`` snapshots for TF-IDF cosine search (D3)."""
    for step, _results in _iter_tfidf_execution(
        query,
        index,
        docs_by_id,
        use_stemmer=use_stemmer,
        expand_synonyms=expand_synonyms,
        limit=limit,
    ):
        yield step


def _bm25_idf(num_docs: int, df: int) -> float:
    """Compute strictly positive BM25 IDF: ``ln((N - df + 0.5) / (df + 0.5) + 1.0)`` (D5)."""
    if num_docs <= 0 or df <= 0:
        return 0.0
    ratio = (num_docs - df + 0.5) / (df + 0.5)
    # Guard against hypothetical df > num_docs in synthetic mocks
    inner = max(ratio + 1.0, 1.0)
    return math.log(inner)


def _iter_bm25_execution(
    query: str,
    index: InvertedIndexProtocol,
    docs_by_id: dict[str, ProcedureDoc],
    *,
    use_stemmer: bool = True,
    expand_synonyms: bool = True,
    k1: float = 1.2,
    b: float = 0.75,
    limit: int | None = None,
) -> Iterator[tuple[TraceStep, list[SearchResult] | None]]:
    """Shared deterministic execution core for ``search_bm25`` and ``trace_search_bm25``."""
    step_idx = 0
    raw_pairs, term_counts, expansion_weights = _aggregate_query_terms(
        query,
        use_stemmer=use_stemmer,
        expand_synonyms=expand_synonyms,
    )

    yield (
        TraceStep(
            step_index=step_idx,
            stage="preprocess_query",
            description=(
                f"Preprocessed query into {len(raw_pairs)} token(s) "
                f"({len(term_counts)} unique term(s))."
            ),
            payload={
                "raw_query": query,
                "use_stemmer": use_stemmer,
                "expand_synonyms": expand_synonyms,
                "tokens": [{"term": t, "weight": w} for t, w in raw_pairs],
                "term_counts": dict(term_counts),
            },
        ),
        None,
    )
    step_idx += 1

    num_docs = index.stats.num_docs
    avgdl_w = index.stats.avg_doc_length

    term_idfs: dict[str, float] = {}
    if num_docs > 0 and term_counts:
        for term in term_counts:
            df_val = index.df(term)
            if df_val > 0:
                idf_val = _bm25_idf(num_docs, df_val)
                if idf_val > 0.0 and math.isfinite(idf_val):
                    term_idfs[term] = idf_val

    yield (
        TraceStep(
            step_index=step_idx,
            stage="compute_bm25_idf",
            description=(
                f"Computed shifted natural-log BM25 IDF for {len(term_idfs)} in-vocabulary term(s)."
            ),
            payload={
                "num_docs": num_docs,
                "avgdl_w": avgdl_w,
                "k1": k1,
                "b": b,
                "bm25_idfs": dict(term_idfs),
            },
        ),
        None,
    )
    step_idx += 1

    if (limit is not None and limit <= 0) or not term_idfs or not docs_by_id:
        yield (
            TraceStep(
                step_index=step_idx,
                stage="score_candidates",
                description="No active BM25 terms or candidate documents to score.",
                payload={"candidates": {}},
            ),
            None,
        )
        step_idx += 1
        yield (
            TraceStep(
                step_index=step_idx,
                stage="rank_results",
                description="Returned 0 BM25 result(s).",
                payload={"ranked_results": [], "total_results": 0},
            ),
            [],
        )
        return

    doc_postings: dict[str, dict[str, Any]] = {}
    for term in term_idfs:
        for posting in index.postings(term):
            if posting.doc_id in docs_by_id:
                doc_postings.setdefault(posting.doc_id, {})[term] = posting

    results: list[SearchResult] = []
    debug_docs: dict[str, dict[str, Any]] = {}

    for doc_id, matched_postings in doc_postings.items():
        doc = docs_by_id.get(doc_id)
        if doc is None:
            continue

        dl_w = index.doc_length(doc_id)
        len_norm = (dl_w / avgdl_w) if avgdl_w > 0.0 else 0.0
        length_factor = k1 * (1.0 - b + b * len_norm)

        details: list[TermScoreDetail] = []
        total_score = 0.0

        for term, idf_val in term_idfs.items():
            posting = matched_postings.get(term)
            if posting is None:
                continue

            w_tf = index.weighted_tf(term, doc_id)
            if w_tf <= 0.0:
                continue

            denom = w_tf + length_factor
            if denom <= 0.0:
                continue

            tf_q = term_counts.get(term, 1)
            exp_w = expansion_weights.get(term, 1.0)
            base_score = idf_val * ((w_tf * (k1 + 1.0)) / denom)
            term_contrib = base_score * exp_w * tf_q

            if not math.isfinite(term_contrib) or term_contrib <= 0.0:
                continue

            total_score += term_contrib
            field_contribs = {
                field_name: index.field_boosts.get(field_name, 1.0) * count
                for field_name, count in posting.field_tfs.items()
            }
            details.append(
                TermScoreDetail(
                    term=term,
                    is_synonym=(exp_w < 1.0),
                    expansion_weight=exp_w,
                    tf=posting.tf,
                    df=index.df(term),
                    idf=idf_val,
                    field_contributions=field_contribs,
                    term_score=term_contrib,
                )
            )

        if total_score <= 0.0 or not math.isfinite(total_score):
            continue

        details.sort(key=lambda d: (-d.term_score, d.term))
        results.append(
            SearchResult(
                doc=doc,
                ir_score=total_score,
                readiness_score=0.0,
                final_score=total_score,
                matched_terms=[d.term for d in details],
                owned_doc_ids=[],
                missing_doc_ids=[],
                term_details=details,
                snippet="",
            )
        )
        debug_docs[doc_id] = {
            "dl_w": dl_w,
            "bm25_score": total_score,
            "matched_terms": [d.term for d in details],
        }

    results.sort(key=lambda r: (-r.ir_score, r.doc.doc_id))
    if limit is not None:
        results = results[:limit]

    yield (
        TraceStep(
            step_index=step_idx,
            stage="score_candidates",
            description=(
                f"Evaluated field-weighted BM25 across {len(debug_docs)} candidate document(s)."
            ),
            payload={
                "candidates": debug_docs,
            },
        ),
        None,
    )
    step_idx += 1

    yield (
        TraceStep(
            step_index=step_idx,
            stage="rank_results",
            description=(
                f"Sorted {len(results)} result(s) by (-ir_score, doc_id)."
            ),
            payload={
                "ranked_results": [
                    {"doc_id": r.doc.doc_id, "ir_score": r.ir_score}
                    for r in results
                ],
                "total_results": len(results),
            },
        ),
        results,
    )


def search_bm25(
    query: str,
    index: InvertedIndexProtocol,
    docs_by_id: dict[str, ProcedureDoc],
    *,
    use_stemmer: bool = True,
    expand_synonyms: bool = True,
    k1: float = 1.2,
    b: float = 0.75,
    limit: int | None = None,
) -> list[SearchResult]:
    """Rank documents using field-weighted Okapi BM25 (D1, D2, D5, D11)."""
    final_results: list[SearchResult] = []
    for _step, results in _iter_bm25_execution(
        query,
        index,
        docs_by_id,
        use_stemmer=use_stemmer,
        expand_synonyms=expand_synonyms,
        k1=k1,
        b=b,
        limit=limit,
    ):
        if results is not None:
            final_results = results
    return final_results


def trace_search_bm25(
    query: str,
    index: InvertedIndexProtocol,
    docs_by_id: dict[str, ProcedureDoc],
    *,
    use_stemmer: bool = True,
    expand_synonyms: bool = True,
    k1: float = 1.2,
    b: float = 0.75,
    limit: int | None = None,
) -> Iterator[TraceStep]:
    """Yield step-by-step ``TraceStep`` snapshots for field-weighted BM25 search (D3)."""
    for step, _results in _iter_bm25_execution(
        query,
        index,
        docs_by_id,
        use_stemmer=use_stemmer,
        expand_synonyms=expand_synonyms,
        k1=k1,
        b=b,
        limit=limit,
    ):
        yield step