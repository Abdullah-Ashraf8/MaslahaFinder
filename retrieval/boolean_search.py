"""Shunting-Yard Boolean retrieval model for MaslahaFinder (Issue #7).

Implements strict pre-normalization lexical tokenisation (D6), operator
precedence ``NOT > AND > OR``, implicit ``AND`` between adjacent terms,
exact set-algebra evaluation against ``InvertedIndexProtocol``, deterministic
ascending ``doc_id`` ordering with ``ir_score = 1.0`` (D11), and a paired
``trace_boolean_search`` generator (D3).

Layer boundary: imports only Python standard library modules and ``core.*``.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Literal

from core.models import (
    InvertedIndexProtocol,
    ProcedureDoc,
    SearchResult,
    TermScoreDetail,
    TraceStep,
)

try:
    from core.preprocessing import preprocess_text as _core_preprocess_text
except ImportError:  # pragma: no cover - defensive fallback before #4 merges
    _core_preprocess_text = None  # type: ignore[assignment]

__all__ = [
    "boolean_search",
    "trace_boolean_search",
]

TokenKind = Literal["TERM", "AND", "OR", "NOT", "LPAREN", "RPAREN"]

_RAW_TOKEN_PATTERN = re.compile(r"\(|\)|[^\s()]+")
_OPERATOR_PRECEDENCE: dict[str, int] = {
    "NOT": 3,
    "AND": 2,
    "OR": 1,
}
_RIGHT_ASSOCIATIVE_OPS: frozenset[str] = frozenset({"NOT"})


@dataclass(frozen=True)
class _LexToken:
    """Single lexical token produced by raw Boolean query scanning."""

    kind: TokenKind
    raw: str
    implicit: bool = False


@dataclass(frozen=True)
class _ProcessedTermToken:
    """Term token enriched with normalized/stemmed query tokens."""

    raw: str
    terms: tuple[str, ...]


@dataclass(frozen=True)
class _OpToken:
    """Operator token inside the postfix (RPN) instruction stream."""

    kind: Literal["AND", "OR", "NOT"]
    raw: str
    implicit: bool = False


_PostfixItem = _ProcessedTermToken | _OpToken


def _preprocess_boolean_term(raw_term: str, *, use_stemmer: bool) -> list[str]:
    """Normalize and optionally stem a single Boolean query term (D6/D8)."""
    if _core_preprocess_text is not None:
        pairs = _core_preprocess_text(
            raw_term,
            use_stemmer=use_stemmer,
            expand_synonyms=False,
            is_query=True,
        )
        return [tok for tok, _weight in pairs if tok]

    import unicodedata

    normalized = unicodedata.normalize("NFKC", raw_term).strip().lower()
    normalized = re.sub(r"[\u064B-\u065F\u0670\u0640]", "", normalized)
    normalized = (
        normalized.replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
        .replace("ى", "ي")
        .replace("ة", "ه")
    )
    return [normalized] if normalized else []


def _classify_raw_token(raw: str) -> _LexToken:
    """Classify a raw whitespace/paren-delimited token before normalization (D6)."""
    if raw == "(":
        return _LexToken(kind="LPAREN", raw=raw)
    if raw == ")":
        return _LexToken(kind="RPAREN", raw=raw)

    upper = raw.upper()
    if upper == "AND" or raw == "و":
        return _LexToken(kind="AND", raw=raw)
    if upper == "OR" or raw in {"أو", "او"}:
        return _LexToken(kind="OR", raw=raw)
    if upper == "NOT" or raw == "ليس":
        return _LexToken(kind="NOT", raw=raw)

    return _LexToken(kind="TERM", raw=raw)


def _tokenize_and_validate(query: str) -> tuple[list[_LexToken], list[_LexToken]]:
    """Lexically split ``query``, insert implicit ``AND``s, and validate grammar."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Boolean query must not be empty.")

    raw_pieces = _RAW_TOKEN_PATTERN.findall(query)
    if not raw_pieces:
        raise ValueError("Boolean query must not be empty.")

    raw_tokens = [_classify_raw_token(piece) for piece in raw_pieces]

    # Insert implicit AND between adjacent operands:
    # (TERM | RPAREN) followed by (TERM | LPAREN | NOT)
    expanded: list[_LexToken] = []
    for tok in raw_tokens:
        if expanded:
            prev = expanded[-1]
            if prev.kind in {"TERM", "RPAREN"} and tok.kind in {"TERM", "LPAREN", "NOT"}:
                expanded.append(_LexToken(kind="AND", raw="AND", implicit=True))
        expanded.append(tok)

    # Validate syntax and parenthesis balance before Shunting-Yard
    paren_depth = 0
    expect_operand = True

    for idx, tok in enumerate(expanded):
        if expect_operand:
            if tok.kind == "LPAREN":
                paren_depth += 1
            elif tok.kind == "NOT":
                # Unary prefix NOT stays in expect_operand state
                continue
            elif tok.kind == "TERM":
                expect_operand = False
            elif tok.kind == "RPAREN":
                if idx > 0 and expanded[idx - 1].kind == "LPAREN":
                    raise ValueError(
                        "Empty parentheses '()' are not allowed in Boolean query."
                    )
                raise ValueError(
                    f"Unexpected ')' after '{expanded[idx - 1].raw}' in Boolean query."
                )
            else:
                # Binary AND / OR where an operand was expected
                if idx == 0:
                    raise ValueError(
                        f"Unexpected binary operator '{tok.raw}' at start of Boolean query."
                    )
                raise ValueError(
                    f"Unexpected binary operator '{tok.raw}' after '{expanded[idx - 1].raw}'."
                )
        else:
            if tok.kind == "RPAREN":
                if paren_depth == 0:
                    raise ValueError(
                        "Unbalanced parentheses: unexpected ')' in Boolean query."
                    )
                paren_depth -= 1
            elif tok.kind in {"AND", "OR"}:
                expect_operand = True
            else:
                raise ValueError(
                    f"Unexpected token '{tok.raw}' in Boolean query."
                )

    if expect_operand:
        last_tok = expanded[-1]
        raise ValueError(
            f"Trailing operator or unclosed group '{last_tok.raw}' at end of Boolean query."
        )

    if paren_depth != 0:
        raise ValueError(
            "Unbalanced parentheses: missing closing ')' in Boolean query."
        )

    return raw_tokens, expanded


def _shunting_yard(
    tokens: list[_LexToken],
    *,
    use_stemmer: bool,
) -> list[_PostfixItem]:
    """Convert validated infix tokens into postfix (RPN) order."""
    output: list[_PostfixItem] = []
    op_stack: list[_LexToken] = []

    for tok in tokens:
        if tok.kind == "TERM":
            processed = tuple(_preprocess_boolean_term(tok.raw, use_stemmer=use_stemmer))
            output.append(_ProcessedTermToken(raw=tok.raw, terms=processed))
        elif tok.kind == "LPAREN":
            op_stack.append(tok)
        elif tok.kind == "RPAREN":
            while op_stack and op_stack[-1].kind != "LPAREN":
                top = op_stack.pop()
                output.append(
                    _OpToken(
                        kind=top.kind,  # type: ignore[arg-type]
                        raw=top.raw,
                        implicit=top.implicit,
                    )
                )
            if not op_stack:
                raise ValueError(
                    "Unbalanced parentheses: unexpected ')' in Boolean query."
                )
            op_stack.pop()  # discard LPAREN
        elif tok.kind in _OPERATOR_PRECEDENCE:
            prec = _OPERATOR_PRECEDENCE[tok.kind]
            is_right = tok.kind in _RIGHT_ASSOCIATIVE_OPS
            while op_stack and op_stack[-1].kind in _OPERATOR_PRECEDENCE:
                top_prec = _OPERATOR_PRECEDENCE[op_stack[-1].kind]
                if (not is_right and top_prec >= prec) or (is_right and top_prec > prec):
                    top = op_stack.pop()
                    output.append(
                        _OpToken(
                            kind=top.kind,  # type: ignore[arg-type]
                            raw=top.raw,
                            implicit=top.implicit,
                        )
                    )
                else:
                    break
            op_stack.append(tok)

    while op_stack:
        top = op_stack.pop()
        if top.kind == "LPAREN":
            raise ValueError(
                "Unbalanced parentheses: missing closing ')' in Boolean query."
            )
        output.append(
            _OpToken(
                kind=top.kind,  # type: ignore[arg-type]
                raw=top.raw,
                implicit=top.implicit,
            )
        )

    return output


def _build_search_results(
    matched_doc_ids: list[str],
    index: InvertedIndexProtocol,
    docs_by_id: dict[str, ProcedureDoc],
    doc_matched_terms: dict[str, set[str]],
) -> list[SearchResult]:
    """Construct sorted ``SearchResult`` items with ``ir_score = 1.0`` (D11)."""
    # Pre-index postings for matched terms to populate TermScoreDetail cleanly
    all_matched_terms: set[str] = set()
    for doc_id in matched_doc_ids:
        all_matched_terms.update(doc_matched_terms.get(doc_id, set()))

    postings_lookup: dict[str, dict[str, Any]] = {}
    for term in sorted(all_matched_terms):
        postings_lookup[term] = {p.doc_id: p for p in index.postings(term)}

    results: list[SearchResult] = []
    for doc_id in matched_doc_ids:
        doc = docs_by_id.get(doc_id)
        if doc is None:
            continue

        terms_for_doc = sorted(doc_matched_terms.get(doc_id, set()))
        details: list[TermScoreDetail] = []
        for term in terms_for_doc:
            posting = postings_lookup.get(term, {}).get(doc_id)
            tf_val = posting.tf if posting is not None else 0
            field_contribs = (
                {
                    field_name: index.field_boosts.get(field_name, 1.0) * count
                    for field_name, count in posting.field_tfs.items()
                }
                if posting is not None
                else {}
            )
            details.append(
                TermScoreDetail(
                    term=term,
                    is_synonym=False,
                    expansion_weight=1.0,
                    tf=tf_val,
                    df=index.df(term),
                    idf=index.idf(term),
                    field_contributions=field_contribs,
                    term_score=1.0,
                )
            )

        results.append(
            SearchResult(
                doc=doc,
                ir_score=1.0,
                readiness_score=0.0,
                final_score=1.0,
                matched_terms=terms_for_doc,
                owned_doc_ids=[],
                missing_doc_ids=[],
                term_details=details,
                snippet="",
            )
        )

    return results


def _iter_boolean_execution(
    query: str,
    index: InvertedIndexProtocol,
    docs_by_id: dict[str, ProcedureDoc],
    *,
    use_stemmer: bool = True,
) -> Iterator[tuple[TraceStep, list[SearchResult] | None]]:
    """Shared deterministic execution core yielding ``(TraceStep, results_or_None)``."""
    step_idx = 0

    raw_tokens, explicit_tokens = _tokenize_and_validate(query)
    yield (
        TraceStep(
            step_index=step_idx,
            stage="tokenize",
            description=(
                "Tokenized raw Boolean query before normalization and inserted implicit AND operators."
            ),
            payload={
                "raw_query": query,
                "raw_tokens": [tok.raw for tok in raw_tokens],
                "explicit_tokens": [
                    {
                        "kind": tok.kind,
                        "raw": tok.raw,
                        "implicit": tok.implicit,
                    }
                    for tok in explicit_tokens
                ],
            },
        ),
        None,
    )
    step_idx += 1

    postfix = _shunting_yard(explicit_tokens, use_stemmer=use_stemmer)
    universe: set[str] = set(index.all_doc_ids())

    yield (
        TraceStep(
            step_index=step_idx,
            stage="shunting_yard",
            description=(
                "Converted infix expression to postfix (RPN) using precedence NOT > AND > OR."
            ),
            payload={
                "postfix": [
                    list(item.terms) if isinstance(item, _ProcessedTermToken) else item.kind
                    for item in postfix
                ],
                "universe_size": len(universe),
            },
        ),
        None,
    )
    step_idx += 1

    # Evaluation stack entries: (doc_id_set | None_if_stopword, per_doc_matched_terms)
    eval_stack: list[tuple[set[str] | None, dict[str, set[str]]]] = []

    for item in postfix:
        if isinstance(item, _ProcessedTermToken):
            if not item.terms:
                # Pure stopword / punctuation token: push neutral marker so valid
                # queries like "عايز تجنيد" do not wipe out adjacent clauses.
                eval_stack.append((None, {}))
                yield (
                    TraceStep(
                        step_index=step_idx,
                        stage="postings_lookup",
                        description=(
                            f"Term '{item.raw}' reduced to no indexable tokens (stopword/punctuation); skipped."
                        ),
                        payload={
                            "raw_term": item.raw,
                            "processed_terms": [],
                            "matched_doc_ids": [],
                            "count": 0,
                        },
                    ),
                    None,
                )
                step_idx += 1
                continue

            term_doc_set: set[str] | None = None
            per_doc_terms: dict[str, set[str]] = {}

            for sub_term in item.terms:
                postings = index.postings(sub_term)
                sub_docs = {p.doc_id for p in postings}
                if term_doc_set is None:
                    term_doc_set = set(sub_docs)
                else:
                    term_doc_set &= sub_docs

                for d_id in sub_docs:
                    per_doc_terms.setdefault(d_id, set()).add(sub_term)

            resolved_set = term_doc_set if term_doc_set is not None else set()
            filtered_terms = {
                d_id: set(per_doc_terms.get(d_id, set()))
                for d_id in resolved_set
            }
            eval_stack.append((resolved_set, filtered_terms))

            sorted_ids = sorted(resolved_set)
            yield (
                TraceStep(
                    step_index=step_idx,
                    stage="postings_lookup",
                    description=(
                        f"Looked up '{item.raw}' -> {list(item.terms)}: matched {len(sorted_ids)} document(s)."
                    ),
                    payload={
                        "raw_term": item.raw,
                        "processed_terms": list(item.terms),
                        "matched_doc_ids": sorted_ids,
                        "count": len(sorted_ids),
                    },
                ),
                None,
            )
            step_idx += 1

        elif item.kind == "NOT":
            if not eval_stack:
                raise ValueError("Malformed Boolean expression: missing operand for 'NOT'.")
            operand_set, _operand_terms = eval_stack.pop()
            if operand_set is None:
                eval_stack.append((None, {}))
                result_sorted: list[str] = []
            else:
                negated = universe - operand_set
                eval_stack.append((negated, {}))
                result_sorted = sorted(negated)

            yield (
                TraceStep(
                    step_index=step_idx,
                    stage="set_not",
                    description=(
                        f"Applied unary NOT: matched {len(result_sorted)} document(s)."
                    ),
                    payload={
                        "operator": "NOT",
                        "result_doc_ids": result_sorted,
                        "count": len(result_sorted),
                    },
                ),
                None,
            )
            step_idx += 1

        elif item.kind == "AND":
            if len(eval_stack) < 2:
                raise ValueError("Malformed Boolean expression: missing operand for 'AND'.")
            right_set, right_terms = eval_stack.pop()
            left_set, left_terms = eval_stack.pop()

            if left_set is None and right_set is None:
                merged_set: set[str] | None = None
                merged_terms: dict[str, set[str]] = {}
            elif left_set is None:
                merged_set = right_set
                merged_terms = right_terms
            elif right_set is None:
                merged_set = left_set
                merged_terms = left_terms
            else:
                merged_set = left_set & right_set
                merged_terms = {
                    d_id: (left_terms.get(d_id, set()) | right_terms.get(d_id, set()))
                    for d_id in merged_set
                }

            eval_stack.append((merged_set, merged_terms))
            result_sorted = sorted(merged_set) if merged_set is not None else []
            yield (
                TraceStep(
                    step_index=step_idx,
                    stage="set_and",
                    description=(
                        f"Applied binary AND: intersection produced {len(result_sorted)} document(s)."
                    ),
                    payload={
                        "operator": "AND",
                        "implicit": item.implicit,
                        "result_doc_ids": result_sorted,
                        "count": len(result_sorted),
                    },
                ),
                None,
            )
            step_idx += 1

        elif item.kind == "OR":
            if len(eval_stack) < 2:
                raise ValueError("Malformed Boolean expression: missing operand for 'OR'.")
            right_set, right_terms = eval_stack.pop()
            left_set, left_terms = eval_stack.pop()

            if left_set is None and right_set is None:
                merged_set = None
                merged_terms = {}
            elif left_set is None:
                merged_set = right_set
                merged_terms = right_terms
            elif right_set is None:
                merged_set = left_set
                merged_terms = left_terms
            else:
                merged_set = left_set | right_set
                merged_terms = {
                    d_id: (left_terms.get(d_id, set()) | right_terms.get(d_id, set()))
                    for d_id in merged_set
                }

            eval_stack.append((merged_set, merged_terms))
            result_sorted = sorted(merged_set) if merged_set is not None else []
            yield (
                TraceStep(
                    step_index=step_idx,
                    stage="set_or",
                    description=(
                        f"Applied binary OR: union produced {len(result_sorted)} document(s)."
                    ),
                    payload={
                        "operator": "OR",
                        "result_doc_ids": result_sorted,
                        "count": len(result_sorted),
                    },
                ),
                None,
            )
            step_idx += 1

    if len(eval_stack) != 1:
        raise ValueError("Malformed Boolean query: expression did not reduce to a single result.")

    final_set, final_terms = eval_stack[0]
    ordered_doc_ids = sorted(final_set) if final_set is not None else []
    results = _build_search_results(ordered_doc_ids, index, docs_by_id, final_terms)

    yield (
        TraceStep(
            step_index=step_idx,
            stage="rank_results",
            description=(
                f"Sorted {len(results)} matching document(s) by ascending doc_id with ir_score=1.0."
            ),
            payload={
                "matched_doc_ids": [res.doc.doc_id for res in results],
                "total_matches": len(results),
            },
        ),
        results,
    )


def boolean_search(
    query: str,
    index: InvertedIndexProtocol,
    docs_by_id: dict[str, ProcedureDoc],
    *,
    use_stemmer: bool = True,
) -> list[SearchResult]:
    """Execute a Boolean retrieval query with precedence ``NOT > AND > OR``.

    Operators are recognized only as standalone tokens (D6):
    ``AND`` / ``و``, ``OR`` / ``أو`` / ``او``, and ``NOT`` / ``ليس``.
    Adjacent terms act as implicit ``AND``. Matching documents receive
    ``ir_score = 1.0`` and are sorted by ascending ``doc_id`` (D11).
    """
    final_results: list[SearchResult] = []
    for _step, results in _iter_boolean_execution(
        query,
        index,
        docs_by_id,
        use_stemmer=use_stemmer,
    ):
        if results is not None:
            final_results = results
    return final_results


def trace_boolean_search(
    query: str,
    index: InvertedIndexProtocol,
    docs_by_id: dict[str, ProcedureDoc],
    *,
    use_stemmer: bool = True,
) -> Iterator[TraceStep]:
    """Yield step-by-step ``TraceStep`` snapshots for a Boolean search query (D3)."""
    for step, _results in _iter_boolean_execution(
        query,
        index,
        docs_by_id,
        use_stemmer=use_stemmer,
    ):
        yield step