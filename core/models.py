"""Shared domain models and data contracts for MaslahaFinder."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ProcedureDoc:
    """Represents a single Egyptian administrative or university procedure."""

    doc_id: str
    title_ar: str
    title_en: str
    authority: str
    channel: str = "In-Person"
    processing_days: int = 1
    fee_egp: float = 0.0
    required_docs: list[str] = field(default_factory=list)
    steps: list[str] = field(default_factory=list)
    legal_basis: str = ""
    source_url: str = ""
    last_verified: str = ""
    synonyms: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Posting:
    """Inverted index posting entry for a term inside a specific document."""

    doc_id: str
    tf: int
    field_tfs: dict[str, int] = field(default_factory=dict)
    positions: list[int] = field(default_factory=list)


@dataclass
class IndexStats:
    """Corpus-level statistics maintained by the inverted index."""

    total_docs: int = 0
    avg_doc_length: float = 0.0
    doc_lengths: dict[str, int] = field(default_factory=dict)
    df_table: dict[str, int] = field(default_factory=dict)
    idf_table: dict[str, float] = field(default_factory=dict)


@dataclass
class WalletItem:
    """Represents a canonical document type in the user's My Documents Wallet."""

    doc_type_id: str
    name_ar: str
    name_en: str
    aliases: list[str] = field(default_factory=list)
    produced_by_proc_id: str | None = None
    owned: bool = False


@dataclass(frozen=True)
class TermContribution:
    """Per-term mathematical breakdown displayed in the IR X-Ray Inspector."""

    term: str
    tf: int
    df: int
    idf: float
    weight: float
    field_boost: float = 1.0


@dataclass
class SearchResult:
    """Ranked search result returned by retrieval modules to the UI."""

    procedure: ProcedureDoc
    ir_score: float
    readiness_score: float = 0.0
    final_score: float = 0.0
    matched_terms: list[str] = field(default_factory=list)
    owned_required_docs: list[str] = field(default_factory=list)
    missing_required_docs: list[str] = field(default_factory=list)
    term_breakdown: list[TermContribution] = field(default_factory=list)
    snippet: str = ""


@dataclass
class PrerequisiteNode:
    """Node in a recursive missing-document prerequisite resolution tree."""

    doc_type_id: str
    name_ar: str
    name_en: str
    owned: bool
    producing_procedure: ProcedureDoc | None = None
    children: list[PrerequisiteNode] = field(default_factory=list)
    cycle_detected: bool = False


@dataclass(frozen=True)
class TraceStep:
    """Yielded by Two-Function generators for live step-by-step IR X-Ray playback."""

    stage: str
    description: str
    data: dict[str, Any] = field(default_factory=dict)