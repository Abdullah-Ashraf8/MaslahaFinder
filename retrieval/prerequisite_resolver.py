"""Recursive prerequisite DAG resolver with cycle protection (Issue #10).

Resolves multi-hop document dependencies for a target :class:`ProcedureDoc`
against the user's owned document set and canonical :class:`DocTaxonomyItem`
registry, computing D10 dual day totals (critical-path vs. sequential) and
total fees while guarding against cycles and dangling references.

Layer boundary: pure standard library + ``core.models`` only (no Qt imports).
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from core.models import (
    DocTaxonomyItem,
    PrerequisiteChain,
    PrerequisiteNode,
    ProcedureDoc,
    TraceStep,
)

__all__ = [
    "resolve_prerequisite_chain",
    "trace_prerequisite_chain",
]


def _resolve_internal(
    target_proc: ProcedureDoc,
    owned_doc_ids: set[str],
    taxonomy: dict[str, DocTaxonomyItem],
    docs_by_id: dict[str, ProcedureDoc],
) -> tuple[PrerequisiteChain, list[TraceStep]]:
    """Run deterministic DFS prerequisite resolution and record trace steps."""
    owned_set = set(owned_doc_ids)
    steps: list[TraceStep] = []
    warnings: list[str] = []

    ordered_proc_ids: list[str] = []
    seen_proc_ids: set[str] = set()

    missing_doc_ids: list[str] = []
    seen_missing_doc_ids: set[str] = set()

    any_cycle = False

    def _emit(stage: str, description: str, payload: dict[str, Any]) -> None:
        steps.append(
            TraceStep(
                step_index=len(steps),
                stage=stage,
                description=description,
                payload=payload,
            )
        )

    _emit(
        "init",
        f"Start prerequisite resolution for procedure '{target_proc.doc_id}'.",
        {
            "target_proc_id": target_proc.doc_id,
            "title_ar": target_proc.title_ar,
            "title_en": target_proc.title_en,
            "required_doc_ids": list(target_proc.required_doc_ids),
            "owned_doc_ids": sorted(owned_set),
        },
    )

    def _resolve_doc(
        doc_id: str,
        active_proc_ids: frozenset[str],
        active_doc_ids: frozenset[str],
        depth: int,
    ) -> tuple[PrerequisiteNode, int]:
        """Resolve one required document node and return ``(node, critical_days)``."""
        nonlocal any_cycle

        tax_item = taxonomy.get(doc_id)
        if tax_item is None:
            name_ar = doc_id
            name_en = doc_id
            produced_by: str | None = None
        else:
            name_ar = tax_item.name_ar
            name_en = tax_item.name_en
            produced_by = tax_item.produced_by_proc_id or None

        is_owned = doc_id in owned_set
        if is_owned:
            _emit(
                "check_document",
                f"Document '{doc_id}' is owned; pruning prerequisite subtree.",
                {
                    "doc_id": doc_id,
                    "depth": depth,
                    "owned": True,
                    "produced_by_proc_id": produced_by,
                    "status": "owned_pruned",
                },
            )
            return (
                PrerequisiteNode(
                    doc_id=doc_id,
                    name_ar=name_ar,
                    name_en=name_en,
                    owned=True,
                    produced_by_proc_id=produced_by,
                    children=[],
                    cycle_detected=False,
                ),
                0,
            )

        if tax_item is None:
            warn_msg = (
                f"Required document '{doc_id}' was not found in taxonomy; "
                "treating as a manual leaf document."
            )
            if warn_msg not in warnings:
                warnings.append(warn_msg)
            _emit(
                "check_document",
                f"Document '{doc_id}' missing from taxonomy; treated as manual leaf.",
                {
                    "doc_id": doc_id,
                    "depth": depth,
                    "owned": False,
                    "produced_by_proc_id": None,
                    "status": "unknown_taxonomy_leaf",
                },
            )
            if doc_id not in seen_missing_doc_ids:
                seen_missing_doc_ids.add(doc_id)
                missing_doc_ids.append(doc_id)
            return (
                PrerequisiteNode(
                    doc_id=doc_id,
                    name_ar=name_ar,
                    name_en=name_en,
                    owned=False,
                    produced_by_proc_id=None,
                    children=[],
                    cycle_detected=False,
                ),
                0,
            )

        if produced_by is None:
            _emit(
                "check_document",
                f"Document '{doc_id}' has no producer procedure (obtain manually).",
                {
                    "doc_id": doc_id,
                    "depth": depth,
                    "owned": False,
                    "produced_by_proc_id": None,
                    "status": "manual_leaf",
                },
            )
            if doc_id not in seen_missing_doc_ids:
                seen_missing_doc_ids.add(doc_id)
                missing_doc_ids.append(doc_id)
            return (
                PrerequisiteNode(
                    doc_id=doc_id,
                    name_ar=name_ar,
                    name_en=name_en,
                    owned=False,
                    produced_by_proc_id=None,
                    children=[],
                    cycle_detected=False,
                ),
                0,
            )

        producer_proc = docs_by_id.get(produced_by)
        if producer_proc is None:
            warn_msg = (
                f"Producer procedure '{produced_by}' for document '{doc_id}' "
                "was not found in corpus; treating as a manual leaf document."
            )
            if warn_msg not in warnings:
                warnings.append(warn_msg)
            _emit(
                "check_document",
                f"Producer '{produced_by}' for '{doc_id}' not found; treated as leaf.",
                {
                    "doc_id": doc_id,
                    "depth": depth,
                    "owned": False,
                    "produced_by_proc_id": produced_by,
                    "status": "missing_producer_leaf",
                },
            )
            if doc_id not in seen_missing_doc_ids:
                seen_missing_doc_ids.add(doc_id)
                missing_doc_ids.append(doc_id)
            return (
                PrerequisiteNode(
                    doc_id=doc_id,
                    name_ar=name_ar,
                    name_en=name_en,
                    owned=False,
                    produced_by_proc_id=produced_by,
                    children=[],
                    cycle_detected=False,
                ),
                0,
            )

        if produced_by in active_proc_ids or doc_id in active_doc_ids:
            any_cycle = True
            warn_msg = (
                f"Cycle detected while resolving document '{doc_id}' "
                f"(produced by '{produced_by}')."
            )
            if warn_msg not in warnings:
                warnings.append(warn_msg)
            _emit(
                "cycle_detected",
                warn_msg,
                {
                    "doc_id": doc_id,
                    "depth": depth,
                    "produced_by_proc_id": produced_by,
                    "active_proc_ids": sorted(active_proc_ids),
                    "active_doc_ids": sorted(active_doc_ids),
                },
            )
            if doc_id not in seen_missing_doc_ids:
                seen_missing_doc_ids.add(doc_id)
                missing_doc_ids.append(doc_id)
            return (
                PrerequisiteNode(
                    doc_id=doc_id,
                    name_ar=name_ar,
                    name_en=name_en,
                    owned=False,
                    produced_by_proc_id=produced_by,
                    children=[],
                    cycle_detected=True,
                ),
                0,
            )

        _emit(
            "check_document",
            f"Expanding producer procedure '{produced_by}' for missing document '{doc_id}'.",
            {
                "doc_id": doc_id,
                "depth": depth,
                "owned": False,
                "produced_by_proc_id": produced_by,
                "status": "expand_producer",
            },
        )

        next_active_procs = active_proc_ids | {produced_by}
        next_active_docs = active_doc_ids | {doc_id}

        child_nodes: list[PrerequisiteNode] = []
        max_child_days = 0
        for sub_doc_id in producer_proc.required_doc_ids:
            sub_node, sub_days = _resolve_doc(
                sub_doc_id,
                next_active_procs,
                next_active_docs,
                depth + 1,
            )
            child_nodes.append(sub_node)
            if sub_days > max_child_days:
                max_child_days = sub_days

        if produced_by not in seen_proc_ids:
            seen_proc_ids.add(produced_by)
            ordered_proc_ids.append(produced_by)

        if doc_id not in seen_missing_doc_ids:
            seen_missing_doc_ids.add(doc_id)
            missing_doc_ids.append(doc_id)

        branch_days = max(0, int(producer_proc.processing_days)) + max_child_days
        return (
            PrerequisiteNode(
                doc_id=doc_id,
                name_ar=name_ar,
                name_en=name_en,
                owned=False,
                produced_by_proc_id=produced_by,
                children=child_nodes,
                cycle_detected=False,
            ),
            branch_days,
        )

    root_nodes: list[PrerequisiteNode] = []
    max_root_branch_days = 0
    initial_active_procs = frozenset({target_proc.doc_id})
    initial_active_docs: frozenset[str] = frozenset()

    for req_doc_id in target_proc.required_doc_ids:
        node, branch_days = _resolve_doc(
            req_doc_id,
            initial_active_procs,
            initial_active_docs,
            depth=1,
        )
        root_nodes.append(node)
        if branch_days > max_root_branch_days:
            max_root_branch_days = branch_days

    if target_proc.doc_id not in seen_proc_ids:
        seen_proc_ids.add(target_proc.doc_id)
        ordered_proc_ids.append(target_proc.doc_id)

    _emit(
        "topological_order",
        "Computed topological execution order (prerequisites first, target last).",
        {
            "ordered_proc_ids": list(ordered_proc_ids),
            "missing_doc_ids": list(missing_doc_ids),
        },
    )

    total_estimated_days = max(0, int(target_proc.processing_days)) + max_root_branch_days

    total_sequential_days = 0
    total_estimated_fee_egp = 0.0
    for pid in ordered_proc_ids:
        proc_obj = target_proc if pid == target_proc.doc_id else docs_by_id.get(pid)
        if proc_obj is not None:
            total_sequential_days += max(0, int(proc_obj.processing_days))
            total_estimated_fee_egp += float(proc_obj.fee_egp)

    chain = PrerequisiteChain(
        target_doc_id=target_proc.doc_id,
        tree=root_nodes,
        ordered_proc_ids=ordered_proc_ids,
        missing_doc_ids=missing_doc_ids,
        total_missing_docs=len(missing_doc_ids),
        total_estimated_days=total_estimated_days,
        total_sequential_days=total_sequential_days,
        total_estimated_fee_egp=total_estimated_fee_egp,
        cycle_detected=any_cycle,
        warnings=warnings,
    )

    _emit(
        "aggregate_totals",
        "Aggregated D10 critical-path days, sequential days, and fees.",
        {
            "total_missing_docs": chain.total_missing_docs,
            "total_estimated_days": chain.total_estimated_days,
            "total_sequential_days": chain.total_sequential_days,
            "total_estimated_fee_egp": chain.total_estimated_fee_egp,
            "cycle_detected": chain.cycle_detected,
            "warnings": list(chain.warnings),
        },
    )

    return chain, steps


def resolve_prerequisite_chain(
    target_proc: ProcedureDoc,
    owned_doc_ids: set[str],
    taxonomy: dict[str, DocTaxonomyItem],
    docs_by_id: dict[str, ProcedureDoc],
) -> PrerequisiteChain:
    """Resolve the recursive prerequisite DAG for ``target_proc`` with D10 totals."""
    chain, _ = _resolve_internal(target_proc, owned_doc_ids, taxonomy, docs_by_id)
    return chain


def trace_prerequisite_chain(
    target_proc: ProcedureDoc,
    owned_doc_ids: set[str],
    taxonomy: dict[str, DocTaxonomyItem],
    docs_by_id: dict[str, ProcedureDoc],
) -> Iterator[TraceStep]:
    """Yield ordered :class:`TraceStep` snapshots for X-Ray prerequisite playback."""
    _, steps = _resolve_internal(target_proc, owned_doc_ids, taxonomy, docs_by_id)
    yield from steps