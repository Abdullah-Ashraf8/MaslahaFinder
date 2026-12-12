"""Shared domain models and data contracts for MaslahaFinder.

Every layer (``core/``, ``retrieval/`` and ``ui/``) exchanges data through the
dataclasses defined here.  This module is pure standard library: it must never
import ``PySide6`` or ``pyqtgraph``.

Each model offers:

* ``to_dict()``   -> a plain, JSON-serialisable ``dict`` (deep copy).
* ``from_dict()`` -> a validated instance built from such a ``dict``.

Immutability: records that are *facts* about the corpus or one algorithm step
(``ProcedureDoc``, ``DocTaxonomyItem``, ``Posting``, ``TermScoreDetail``,
``TraceStep``) are ``frozen``.  Records that the pipeline legitimately fills in
or updates after construction (``IndexStats``, ``WalletItem``, ``SearchResult``)
are regular typed dataclasses.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping
from dataclasses import MISSING, dataclass, field
from typing import Any, Protocol, TypeVar, runtime_checkable

__all__ = [
    "ProcedureDoc",
    "DocTaxonomyItem",
    "Posting",
    "IndexStats",
    "WalletItem",
    "TermScoreDetail",
    "SearchResult",
    "TraceStep",
    "PrerequisiteNode",
    "PrerequisiteChain",
    "QueryMetrics",
    "EvaluationReport",
    "FailureCase",
    "InvertedIndexProtocol",
]

_T = TypeVar("_T")


# --------------------------------------------------------------------------- #
# Internal (de)serialisation helpers
# --------------------------------------------------------------------------- #
def _str_list(value: Any) -> list[str]:
    return [str(item) for item in value]


def _int_list(value: Any) -> list[int]:
    return [int(item) for item in value]


def _str_int_map(value: Any) -> dict[str, int]:
    return {str(k): int(v) for k, v in dict(value).items()}


def _str_float_map(value: Any) -> dict[str, float]:
    return {str(k): float(v) for k, v in dict(value).items()}


def _optional_str(value: Any) -> str | None:
    return None if value is None else str(value)


def _init_kwargs(
    cls: type[Any],
    data: Mapping[str, Any],
    coerce: Mapping[str, Callable[[Any], Any]] | None = None,
) -> dict[str, Any]:
    """Build constructor kwargs for dataclass ``cls`` from a mapping.

    * Unknown keys are ignored (forward compatibility with richer JSON files).
    * ``None`` for a field that has a default falls back to that default.
    * Missing fields without a default raise one ``ValueError`` naming them all.
    * Containers are copied through ``coerce`` so instances never alias ``data``.
    """
    if not isinstance(data, Mapping):
        raise TypeError(
            f"{cls.__name__}.from_dict expects a mapping, got {type(data).__name__}"
        )
    coerce = coerce or {}
    kwargs: dict[str, Any] = {}
    missing: list[str] = []
    for f in dataclasses.fields(cls):
        has_default = f.default is not MISSING or f.default_factory is not MISSING
        if f.name not in data or (data[f.name] is None and has_default):
            if not has_default:
                missing.append(f.name)
            continue
        value = data[f.name]
        converter = coerce.get(f.name)
        kwargs[f.name] = converter(value) if converter is not None else value
    if missing:
        raise ValueError(
            f"{cls.__name__}.from_dict is missing required field(s): "
            + ", ".join(missing)
        )
    return kwargs


class _DictMixin:
    """Adds ``to_dict`` to the dataclasses below (not a dataclass itself)."""

    def to_dict(self) -> dict[str, Any]:
        """Return a deep-copied, JSON-friendly ``dict`` of this instance."""
        return dataclasses.asdict(self)  # type: ignore[call-overload]


# --------------------------------------------------------------------------- #
# Corpus models
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ProcedureDoc(_DictMixin):
    """A single Egyptian administrative or university procedure."""

    doc_id: str
    title_ar: str
    title_en: str
    authority: str
    channel: str = "In-Person"
    processing_days: int = 0
    fee_egp: float = 0.0
    required_doc_ids: list[str] = field(default_factory=list)
    steps: list[str] = field(default_factory=list)
    fees_and_time: str = ""
    legal_basis: str = ""
    source_url: str = ""
    last_verified: str = ""
    authority_en: str = ""
    steps_en: list[str] = field(default_factory=list)
    fees_and_time_en: str = ""
    legal_basis_en: str = ""

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ProcedureDoc:
        return cls(
            **_init_kwargs(
                cls,
                data,
                {
                    "doc_id": str,
                    "title_ar": str,
                    "title_en": str,
                    "authority": str,
                    "channel": str,
                    "processing_days": int,
                    "fee_egp": float,
                    "required_doc_ids": _str_list,
                    "steps": _str_list,
                    "fees_and_time": str,
                    "legal_basis": str,
                    "source_url": str,
                    "last_verified": str,
                    "authority_en": str,
                    "steps_en": _str_list,
                    "fees_and_time_en": str,
                    "legal_basis_en": str,
                },
            )
        )


@dataclass(frozen=True)
class DocTaxonomyItem(_DictMixin):
    """A canonical document type (e.g. ``doc_old_national_id``) and its aliases."""

    doc_id: str
    name_ar: str
    name_en: str
    aliases: list[str] = field(default_factory=list)
    produced_by_proc_id: str | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DocTaxonomyItem:
        return cls(
            **_init_kwargs(
                cls,
                data,
                {
                    "doc_id": str,
                    "name_ar": str,
                    "name_en": str,
                    "aliases": _str_list,
                    "produced_by_proc_id": _optional_str,
                },
            )
        )


# --------------------------------------------------------------------------- #
# Index models
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Posting(_DictMixin):
    """Inverted-index posting of one term inside one document."""

    doc_id: str
    tf: int
    field_tfs: dict[str, int] = field(default_factory=dict)
    positions: list[int] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Posting:
        return cls(
            **_init_kwargs(
                cls,
                data,
                {
                    "doc_id": str,
                    "tf": int,
                    "field_tfs": _str_int_map,
                    "positions": _int_list,
                },
            )
        )


@dataclass
class IndexStats(_DictMixin):
    """Corpus-level statistics maintained by the inverted index."""

    num_docs: int = 0
    vocab_size: int = 0
    avg_doc_length: float = 0.0
    field_avg_lengths: dict[str, float] = field(default_factory=dict)
    df_table: dict[str, int] = field(default_factory=dict)
    idf_table: dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> IndexStats:
        return cls(
            **_init_kwargs(
                cls,
                data,
                {
                    "num_docs": int,
                    "vocab_size": int,
                    "avg_doc_length": float,
                    "field_avg_lengths": _str_float_map,
                    "df_table": _str_int_map,
                    "idf_table": _str_float_map,
                },
            )
        )


# --------------------------------------------------------------------------- #
# Wallet / ranking / tracing models
# --------------------------------------------------------------------------- #
@dataclass
class WalletItem(_DictMixin):
    """One document type in the user's *My Documents Wallet*."""

    doc_id: str
    name_ar: str
    name_en: str
    owned: bool = False

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WalletItem:
        return cls(
            **_init_kwargs(
                cls,
                data,
                {"doc_id": str, "name_ar": str, "name_en": str, "owned": bool},
            )
        )


@dataclass(frozen=True)
class TermScoreDetail(_DictMixin):
    """Per-term score breakdown shown by the IR X-Ray Inspector."""

    term: str
    is_synonym: bool = False
    expansion_weight: float = 1.0
    tf: int = 0
    df: int = 0
    idf: float = 0.0
    field_contributions: dict[str, float] = field(default_factory=dict)
    term_score: float = 0.0

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TermScoreDetail:
        return cls(
            **_init_kwargs(
                cls,
                data,
                {
                    "term": str,
                    "is_synonym": bool,
                    "expansion_weight": float,
                    "tf": int,
                    "df": int,
                    "idf": float,
                    "field_contributions": _str_float_map,
                    "term_score": float,
                },
            )
        )


@dataclass
class SearchResult(_DictMixin):
    """A ranked procedure returned by the retrieval layer to the UI."""

    doc: ProcedureDoc
    ir_score: float = 0.0
    readiness_score: float = 0.0
    final_score: float = 0.0
    matched_terms: list[str] = field(default_factory=list)
    owned_doc_ids: list[str] = field(default_factory=list)
    missing_doc_ids: list[str] = field(default_factory=list)
    term_details: list[TermScoreDetail] = field(default_factory=list)
    snippet: str = ""

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SearchResult:
        def _doc(value: Any) -> ProcedureDoc:
            return value if isinstance(value, ProcedureDoc) else ProcedureDoc.from_dict(value)

        def _details(value: Any) -> list[TermScoreDetail]:
            return [
                item if isinstance(item, TermScoreDetail) else TermScoreDetail.from_dict(item)
                for item in value
            ]

        return cls(
            **_init_kwargs(
                cls,
                data,
                {
                    "doc": _doc,
                    "ir_score": float,
                    "readiness_score": float,
                    "final_score": float,
                    "matched_terms": _str_list,
                    "owned_doc_ids": _str_list,
                    "missing_doc_ids": _str_list,
                    "term_details": _details,
                    "snippet": str,
                },
            )
        )


@dataclass(frozen=True)
class TraceStep(_DictMixin):
    """Snapshot yielded by every ``trace_*`` generator for X-Ray playback."""

    step_index: int
    stage: str
    description: str
    payload: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TraceStep:
        return cls(
            **_init_kwargs(
                cls,
                data,
                {
                    "step_index": int,
                    "stage": str,
                    "description": str,
                    "payload": lambda v: dict(v),
                },
            )
        )

# --------------------------------------------------------------------------- #
# Prerequisite chain, evaluation & index protocol models (Issue #21)
# --------------------------------------------------------------------------- #
def _bool_val(value: Any) -> bool:
    return bool(value)


@dataclass
class PrerequisiteNode(_DictMixin):
    """One missing or owned document in the recursive prerequisite tree."""

    doc_id: str
    name_ar: str
    name_en: str
    owned: bool = False
    produced_by_proc_id: str | None = None
    children: list[PrerequisiteNode] = field(default_factory=list)
    cycle_detected: bool = False

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PrerequisiteNode:
        def _children(value: Any) -> list[PrerequisiteNode]:
            return [
                item if isinstance(item, PrerequisiteNode) else PrerequisiteNode.from_dict(item)
                for item in value
            ]

        return cls(
            **_init_kwargs(
                cls,
                data,
                {
                    "doc_id": str,
                    "name_ar": str,
                    "name_en": str,
                    "owned": _bool_val,
                    "produced_by_proc_id": _optional_str,
                    "children": _children,
                    "cycle_detected": _bool_val,
                },
            )
        )


@dataclass
class PrerequisiteChain(_DictMixin):
    """Complete topological prerequisite resolution plan with D10 day totals."""

    target_doc_id: str
    tree: list[PrerequisiteNode] = field(default_factory=list)
    ordered_proc_ids: list[str] = field(default_factory=list)
    missing_doc_ids: list[str] = field(default_factory=list)
    total_missing_docs: int = 0
    total_estimated_days: int = 0        # Longest dependency path (D10)
    total_sequential_days: int = 0       # Plain sum (D10)
    total_estimated_fee_egp: float = 0.0
    cycle_detected: bool = False
    warnings: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PrerequisiteChain:
        def _tree(value: Any) -> list[PrerequisiteNode]:
            return [
                item if isinstance(item, PrerequisiteNode) else PrerequisiteNode.from_dict(item)
                for item in value
            ]

        return cls(
            **_init_kwargs(
                cls,
                data,
                {
                    "target_doc_id": str,
                    "tree": _tree,
                    "ordered_proc_ids": _str_list,
                    "missing_doc_ids": _str_list,
                    "total_missing_docs": int,
                    "total_estimated_days": int,
                    "total_sequential_days": int,
                    "total_estimated_fee_egp": float,
                    "cycle_detected": _bool_val,
                    "warnings": _str_list,
                },
            )
        )


@dataclass(frozen=True)
class QueryMetrics(_DictMixin):
    """Evaluation metrics for a single query under one retrieval model."""

    k: int
    precision_at_k: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    average_precision: float = 0.0
    ndcg_at_k: float = 0.0

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> QueryMetrics:
        return cls(
            **_init_kwargs(
                cls,
                data,
                {
                    "k": int,
                    "precision_at_k": float,
                    "recall": float,
                    "f1": float,
                    "average_precision": float,
                    "ndcg_at_k": float,
                },
            )
        )


@dataclass
class EvaluationReport(_DictMixin):
    """Aggregate benchmark report across Boolean, TF-IDF, and BM25 models."""

    k: int
    per_query: dict[str, dict[str, QueryMetrics]] = field(default_factory=dict)
    summary: dict[str, dict[str, float]] = field(default_factory=dict)
    pr_curves: dict[str, list[tuple[float, float]]] = field(default_factory=dict)
    query_texts: dict[str, str] = field(default_factory=dict)
    retrieved: dict[str, dict[str, list[str]]] = field(default_factory=dict)
    relevant: dict[str, list[str]] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EvaluationReport:
        def _per_query(value: Any) -> dict[str, dict[str, QueryMetrics]]:
            out: dict[str, dict[str, QueryMetrics]] = {}
            for model, qmap in dict(value).items():
                out[str(model)] = {
                    str(qid): (qm if isinstance(qm, QueryMetrics) else QueryMetrics.from_dict(qm))
                    for qid, qm in dict(qmap).items()
                }
            return out

        def _summary(value: Any) -> dict[str, dict[str, float]]:
            return {
                str(model): _str_float_map(metrics)
                for model, metrics in dict(value).items()
            }

        def _pr_curves(value: Any) -> dict[str, list[tuple[float, float]]]:
            return {
                str(model): [(float(pt[0]), float(pt[1])) for pt in points]
                for model, points in dict(value).items()
            }

        def _query_texts(value: Any) -> dict[str, str]:
            return {str(qid): str(text) for qid, text in dict(value).items()}

        def _retrieved(value: Any) -> dict[str, dict[str, list[str]]]:
            out: dict[str, dict[str, list[str]]] = {}
            for model, qmap in dict(value).items():
                out[str(model)] = {
                    str(qid): _str_list(doc_ids)
                    for qid, doc_ids in dict(qmap).items()
                }
            return out

        def _relevant(value: Any) -> dict[str, list[str]]:
            return {
                str(qid): _str_list(doc_ids)
                for qid, doc_ids in dict(value).items()
            }

        return cls(
            **_init_kwargs(
                cls,
                data,
                {
                    "k": int,
                    "per_query": _per_query,
                    "summary": _summary,
                    "pr_curves": _pr_curves,
                    "query_texts": _query_texts,
                    "retrieved": _retrieved,
                    "relevant": _relevant,
                },
            )
        )

@dataclass(frozen=True)
class FailureCase(_DictMixin):
    """Diagnostic record for an underperforming query (P@5 < 0.4 or Recall < 0.5)."""

    query_id: str
    model: str
    query_text: str
    precision_at_k: float
    recall: float
    missed_doc_ids: list[str] = field(default_factory=list)
    reason: str = ""

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FailureCase:
        return cls(
            **_init_kwargs(
                cls,
                data,
                {
                    "query_id": str,
                    "model": str,
                    "query_text": str,
                    "precision_at_k": float,
                    "recall": float,
                    "missed_doc_ids": _str_list,
                    "reason": str,
                },
            )
        )


@runtime_checkable
class InvertedIndexProtocol(Protocol):
    """Frozen interface implemented by both InvertedIndex and FakeInvertedIndex."""

    stats: IndexStats
    use_stemmer: bool
    field_boosts: dict[str, float]

    def vocabulary(self) -> set[str]: ...
    def all_doc_ids(self) -> list[str]: ...
    def postings(self, term: str) -> list[Posting]: ...
    def df(self, term: str) -> int: ...
    def idf(self, term: str) -> float: ...
    def weighted_tf(self, term: str, doc_id: str) -> float: ...
    def doc_length(self, doc_id: str) -> float: ...
    def doc_norm(self, doc_id: str) -> float: ...
    def doc_vector(self, doc_id: str, *, with_idf: bool = False) -> dict[str, float]: ...
