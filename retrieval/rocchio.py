"""Rocchio vector relevance feedback (Issue #11).

Layer: ``retrieval/`` -- standard library and ``core.*`` only (no PySide6 /
pyqtgraph).  Everything talks to :class:`core.models.InvertedIndexProtocol`, so
it works with both ``InvertedIndex`` and ``tests.fakes.FakeInvertedIndex``.

Public API (Two-Function pattern, D3)::

    rocchio_refine(query_vector, relevant_doc_ids, non_relevant_doc_ids, index,
                   alpha=1.0, beta=0.75, gamma=0.25, top_terms=8)
        -> (new_query_vector, {term: (old_weight, new_weight)})
    trace_rocchio_refine(...same parameters...) -> Iterator[TraceStep]

Formula
-------
Document vectors are ``index.doc_vector(doc_id, with_idf=True)`` -- the same
idf-weighted space as the query vector produced by ``build_query_vector``::

    q_m = alpha * q0
          + beta  / |Dr|  * sum(d for d in Dr)
          - gamma / |Dnr| * sum(d for d in Dnr)

then every negative weight is clamped to ``0.0``.  Re-query with
``retrieval.ranked_search.search_tfidf_vector(q_m, ...)``.

Behaviour that the spec leaves open (documented, tested)
--------------------------------------------------------
* ``top_terms`` caps the number of *expansion* terms (terms that were not in the
  original query), chosen by highest new weight, ties alphabetical.  Terms of the
  original query are never dropped; if feedback drives one to ``<= 0`` it stays
  in the vector as ``0.0`` and the delta map shows it as ``(old, 0.0)``.
  Expansion terms whose clamped weight is ``0.0`` are not added.
* ``|Dr|`` / ``|Dnr|`` count distinct, *known* document ids.  Duplicates and ids
  that are not in the index are ignored (they neither contribute nor dilute).
* An empty ``Dr`` removes the beta term and an empty ``Dnr`` removes the gamma
  term -- no division by zero.
* The result is deterministic: terms are ordered by ``(-new_weight, term)`` and
  documents are summed in sorted ``doc_id`` order.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from core.models import InvertedIndexProtocol, TraceStep

Index = InvertedIndexProtocol

__all__ = ["rocchio_refine", "trace_rocchio_refine"]

_PREVIEW = 10  # how many terms trace payloads list per step


# --------------------------------------------------------------------------- #
# Shared computation (used by both the pure function and the trace)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class _Computation:
    alpha: float
    beta: float
    gamma: float
    top_terms: int
    original: dict[str, float]
    relevant_used: list[str]
    non_relevant_used: list[str]
    ignored_ids: list[str]
    positive: dict[str, float]   # beta/|Dr| * sum(d)
    negative: dict[str, float]   # gamma/|Dnr| * sum(d)
    raw: dict[str, float]        # before clamping
    clamped_terms: list[str]     # raw < 0
    kept_expansion: list[str]
    dropped_expansion: list[str]
    query_vector: dict[str, float]
    delta: dict[str, tuple[float, float]]


def _usable_ids(ids: Iterable[str] | None, known: set[str]) -> tuple[list[str], list[str]]:
    """Distinct known ids (sorted) and the ids that were ignored."""
    usable: set[str] = set()
    ignored: set[str] = set()
    for doc_id in ids or []:
        if isinstance(doc_id, str) and doc_id in known:
            usable.add(doc_id)
        else:
            ignored.add(str(doc_id))
    return sorted(usable), sorted(ignored)


def _scaled_sum(index: Index, doc_ids: list[str], factor: float) -> dict[str, float]:
    """``factor / len(doc_ids) * sum(doc_vector(d, with_idf=True))`` ( ``{}`` if empty)."""
    if not doc_ids:
        return {}
    totals: dict[str, float] = {}
    for doc_id in doc_ids:
        for term, weight in index.doc_vector(doc_id, with_idf=True).items():
            totals[term] = totals.get(term, 0.0) + weight
    coefficient = factor / len(doc_ids)
    return {term: coefficient * total for term, total in totals.items()}


def _compute(
    query_vector: Mapping[str, float] | None,
    relevant_doc_ids: list[str],
    non_relevant_doc_ids: list[str],
    index: Index,
    alpha: float,
    beta: float,
    gamma: float,
    top_terms: int,
) -> _Computation:
    original = {str(t): float(w) for t, w in (query_vector or {}).items()}
    known = set(index.all_doc_ids())
    relevant, ignored_rel = _usable_ids(relevant_doc_ids, known)
    non_relevant, ignored_non = _usable_ids(non_relevant_doc_ids, known)

    positive = _scaled_sum(index, relevant, beta)
    negative = _scaled_sum(index, non_relevant, gamma)

    terms = sorted(set(original) | set(positive) | set(negative))
    raw = {
        term: alpha * original.get(term, 0.0) + positive.get(term, 0.0) - negative.get(term, 0.0)
        for term in terms
    }
    clamped = {term: (value if value > 0.0 else 0.0) for term, value in raw.items()}
    clamped_terms = [term for term in terms if raw[term] < 0.0]

    expansion = sorted(
        (t for t in terms if t not in original and clamped[t] > 0.0),
        key=lambda t: (-clamped[t], t),
    )
    limit = max(0, int(top_terms))
    kept, dropped = expansion[:limit], expansion[limit:]

    selected = sorted(set(original) | set(kept), key=lambda t: (-clamped[t], t))
    new_vector = {term: clamped[term] for term in selected}
    delta = {term: (original.get(term, 0.0), clamped[term]) for term in selected}

    return _Computation(
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        top_terms=limit,
        original=original,
        relevant_used=relevant,
        non_relevant_used=non_relevant,
        ignored_ids=sorted(set(ignored_rel) | set(ignored_non)),
        positive=positive,
        negative=negative,
        raw=raw,
        clamped_terms=clamped_terms,
        kept_expansion=kept,
        dropped_expansion=dropped,
        query_vector=new_vector,
        delta=delta,
    )


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def rocchio_refine(
    query_vector: dict[str, float],
    relevant_doc_ids: list[str],
    non_relevant_doc_ids: list[str],
    index: Index,
    alpha: float = 1.0,
    beta: float = 0.75,
    gamma: float = 0.25,
    top_terms: int = 8,
) -> tuple[dict[str, float], dict[str, tuple[float, float]]]:
    """Return ``(modified_query_vector, {term: (old_weight, new_weight)})``."""
    result = _compute(
        query_vector, relevant_doc_ids, non_relevant_doc_ids, index, alpha, beta, gamma, top_terms
    )
    return dict(result.query_vector), dict(result.delta)


def _top(weights: Mapping[str, float], count: int = _PREVIEW) -> list[dict[str, Any]]:
    ordered = sorted(weights.items(), key=lambda kv: (-kv[1], kv[0]))[:count]
    return [{"term": term, "weight": weight} for term, weight in ordered]


def trace_rocchio_refine(
    query_vector: dict[str, float],
    relevant_doc_ids: list[str],
    non_relevant_doc_ids: list[str],
    index: Index,
    alpha: float = 1.0,
    beta: float = 0.75,
    gamma: float = 0.25,
    top_terms: int = 8,
) -> Iterator[TraceStep]:
    """Step-by-step view of :func:`rocchio_refine` (same computation, same result)."""
    c = _compute(
        query_vector, relevant_doc_ids, non_relevant_doc_ids, index, alpha, beta, gamma, top_terms
    )
    steps: list[tuple[str, str, dict[str, Any]]] = [
        (
            "start",
            f"Rocchio feedback: {len(c.relevant_used)} relevant, "
            f"{len(c.non_relevant_used)} non-relevant document(s).",
            {
                "formula": "q_m = alpha*q0 + beta/|Dr|*sum(Dr) - gamma/|Dnr|*sum(Dnr), negatives -> 0",
                "alpha": c.alpha,
                "beta": c.beta,
                "gamma": c.gamma,
                "top_terms": c.top_terms,
                "num_query_terms": len(c.original),
                "num_relevant": len(c.relevant_used),
                "num_non_relevant": len(c.non_relevant_used),
                "ignored_doc_ids": list(c.ignored_ids),
            },
        ),
        (
            "relevant_centroid",
            "beta/|Dr| * sum of the relevant documents' idf-weighted vectors."
            if c.relevant_used
            else "No relevant documents: the beta term is skipped.",
            {
                "doc_ids": list(c.relevant_used),
                "coefficient": (c.beta / len(c.relevant_used)) if c.relevant_used else 0.0,
                "num_terms": len(c.positive),
                "top_terms": _top(c.positive),
            },
        ),
        (
            "non_relevant_centroid",
            "gamma/|Dnr| * sum of the non-relevant documents' idf-weighted vectors."
            if c.non_relevant_used
            else "No non-relevant documents: the gamma term is skipped.",
            {
                "doc_ids": list(c.non_relevant_used),
                "coefficient": (c.gamma / len(c.non_relevant_used)) if c.non_relevant_used else 0.0,
                "num_terms": len(c.negative),
                "top_terms": _top(c.negative),
            },
        ),
        (
            "combine",
            f"Combined {len(c.raw)} term(s) before clamping.",
            {
                "original_terms": {
                    t: {"old": c.original[t], "raw": c.raw[t]} for t in sorted(c.original)
                },
                "top_candidates": _top(c.raw),
            },
        ),
        (
            "clamp_negatives",
            f"Clamped {len(c.clamped_terms)} negative weight(s) to 0.0.",
            {"count": len(c.clamped_terms), "clamped_terms": list(c.clamped_terms)},
        ),
        (
            "select_terms",
            f"Kept {len(c.kept_expansion)} expansion term(s) "
            f"(top_terms = {c.top_terms}); original query terms are always kept.",
            {
                "top_terms": c.top_terms,
                "kept_expansion_terms": [
                    {"term": t, "weight": c.query_vector[t]} for t in c.kept_expansion
                ],
                "dropped_expansion_count": len(c.dropped_expansion),
            },
        ),
        (
            "done",
            f"Refined query has {len(c.query_vector)} term(s).",
            {"query_vector": dict(c.query_vector), "delta": dict(c.delta)},
        ),
    ]
    for step_index, (stage, description, payload) in enumerate(steps):
        yield TraceStep(
            step_index=step_index, stage=stage, description=description, payload=payload
        )