"""IR evaluation suite and automated failure analysis (Issue #12).

Implements pure-IR evaluation (D12 — zero wallet blending, zero UI filters)
across Boolean, Slides-Exact TF-IDF cosine, and field-weighted BM25 models
using ``InvertedIndexProtocol`` exclusively.

Metrics computed per query:
* ``precision_at_k`` (P@K)
* ``recall`` (full-list recall over relevant documents)
* ``f1`` (harmonic mean of P@K and Recall)
* ``average_precision`` (AP; averaged across queries to produce MAP)
* ``ndcg_at_k`` (binary when ``grades is None``; graded gain ``2^rel - 1`` otherwise)

Layer boundary: imports only Python standard library modules, ``core.models``,
and sibling pure retrieval modules (zero ``PySide6``/``pyqtgraph``).
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
from pathlib import Path
from typing import Any

from core.models import (
    EvaluationReport,
    FailureCase,
    InvertedIndexProtocol,
    ProcedureDoc,
    QueryMetrics,
)
from retrieval.boolean_search import boolean_search
from retrieval.ranked_search import search_bm25, search_tfidf

__all__ = [
    "compute_query_metrics",
    "evaluate_models",
    "analyze_failures",
]

_MODEL_ORDER: tuple[str, ...] = ("boolean", "tfidf", "bm25")
_RECALL_LEVELS: tuple[float, ...] = tuple(i / 10.0 for i in range(11))
_FRANCO_TOKEN_RE = re.compile(r"(?=.*[A-Za-z])(?=.*[2356789])[A-Za-z0-9]+")


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    """Return unique document IDs while preserving ranking order."""
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def _zero_metrics() -> dict[str, float]:
    return {
        "precision_at_k": 0.0,
        "recall": 0.0,
        "f1": 0.0,
        "average_precision": 0.0,
        "ndcg_at_k": 0.0,
    }


def compute_query_metrics(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int = 5,
    grades: dict[str, int] | None = None,
) -> dict[str, float]:
    """Compute P@K, Recall, F1, Average Precision, and NDCG@K for one query.

    * Returns all ``0.0`` if ``retrieved_ids`` or ``relevant_ids`` is empty.
    * When ``grades is None``, binary relevance (gain ``1`` for relevant, ``0``
      otherwise) is used for NDCG@K.
    * When ``grades`` is provided, exponential graded gain ``(2 ** rel) - 1``
      is applied for qrels grades (e.g. ``0``, ``1``, ``2``).
    """
    if not retrieved_ids or not relevant_ids:
        return _zero_metrics()

    ranked = _dedupe_preserve_order(list(retrieved_ids))
    rel_set = set(relevant_ids)
    num_relevant = len(rel_set)
    if num_relevant == 0:
        return _zero_metrics()

    # Precision@K
    if k > 0:
        top_k = ranked[:k]
        hits_at_k = sum(1 for doc_id in top_k if doc_id in rel_set)
        precision_at_k = hits_at_k / float(k)
    else:
        top_k = []
        precision_at_k = 0.0

    # Recall and Average Precision over the full retrieved ranking
    hits_so_far = 0
    ap_sum = 0.0
    for rank_idx, doc_id in enumerate(ranked, start=1):
        if doc_id in rel_set:
            hits_so_far += 1
            ap_sum += hits_so_far / float(rank_idx)

    recall = hits_so_far / float(num_relevant)
    average_precision = ap_sum / float(num_relevant)

    # F1 (harmonic mean of P@K and Recall)
    denom_f1 = precision_at_k + recall
    f1 = (2.0 * precision_at_k * recall / denom_f1) if denom_f1 > 0.0 else 0.0

    # NDCG@K
    ndcg_at_k = 0.0
    if k > 0:
        if grades is None:
            def _gain(doc_id: str) -> float:
                return 1.0 if doc_id in rel_set else 0.0

            ideal_gains = [1.0] * num_relevant
        else:
            def _gain(doc_id: str) -> float:
                if doc_id in grades:
                    rel_val = max(0, int(grades[doc_id]))
                else:
                    rel_val = 1 if doc_id in rel_set else 0
                return float((2 ** rel_val) - 1) if rel_val > 0 else 0.0

            candidate_docs = rel_set | set(grades.keys())
            ideal_gains = sorted(
                (g for g in (_gain(d) for d in candidate_docs) if g > 0.0),
                reverse=True,
            )

        dcg = 0.0
        for rank_idx, doc_id in enumerate(top_k, start=1):
            gain = _gain(doc_id)
            if gain > 0.0:
                dcg += gain / math.log2(rank_idx + 1)

        idcg = 0.0
        for rank_idx, gain in enumerate(ideal_gains[:k], start=1):
            idcg += gain / math.log2(rank_idx + 1)

        ndcg_at_k = (dcg / idcg) if idcg > 0.0 else 0.0

    return {
        "precision_at_k": precision_at_k,
        "recall": recall,
        "f1": f1,
        "average_precision": average_precision,
        "ndcg_at_k": ndcg_at_k,
    }


def _interpolated_pr_points(
    retrieved_ids: list[str],
    relevant_ids: set[str],
) -> list[float]:
    """Compute 11-point interpolated precision values for a single query."""
    if not retrieved_ids or not relevant_ids:
        return [0.0] * len(_RECALL_LEVELS)

    ranked = _dedupe_preserve_order(retrieved_ids)
    num_rel = len(relevant_ids)
    raw_points: list[tuple[float, float]] = []

    hits = 0
    for rank_idx, doc_id in enumerate(ranked, start=1):
        if doc_id in relevant_ids:
            hits += 1
            raw_points.append((hits / float(num_rel), hits / float(rank_idx)))

    if not raw_points:
        return [0.0] * len(_RECALL_LEVELS)

    interpolated: list[float] = []
    for level in _RECALL_LEVELS:
        prec = max((p for r, p in raw_points if r >= level - 1e-12), default=0.0)
        interpolated.append(prec)
    return interpolated


def _load_queries(queries_path: Path) -> list[dict[str, Any]]:
    """Read benchmark queries JSON file with explicit UTF-8 encoding."""
    raw_text = Path(queries_path).read_text(encoding="utf-8").lstrip("\ufeff").strip()
    if not raw_text:
        return []
    data = json.loads(raw_text)
    if isinstance(data, dict) and isinstance(data.get("queries"), list):
        return [dict(item) for item in data["queries"] if isinstance(item, dict)]
    if isinstance(data, list):
        return [dict(item) for item in data if isinstance(item, dict)]
    return []


def _load_qrels(qrels_path: Path) -> dict[str, dict[str, int]]:
    """Read ``qrels.csv`` (``query_id,doc_id,relevance``) using explicit UTF-8."""
    raw_text = Path(qrels_path).read_text(encoding="utf-8").lstrip("\ufeff")
    if not raw_text.strip():
        return {}

    qrels: dict[str, dict[str, int]] = {}
    reader = csv.DictReader(io.StringIO(raw_text))
    for row in reader:
        if not row:
            continue
        qid = (row.get("query_id") or "").strip()
        did = (row.get("doc_id") or "").strip()
        rel_str = (row.get("relevance") or "").strip()
        if not qid or not did or not rel_str:
            continue
        try:
            rel_val = int(rel_str)
        except ValueError:
            continue
        qrels.setdefault(qid, {})[did] = rel_val
    return qrels


def _run_model_pure_ir(
    model: str,
    query_text: str,
    index: InvertedIndexProtocol,
    docs_by_id: dict[str, ProcedureDoc],
) -> list[str]:
    """Run a single retrieval model in Pure IR mode (D12) and return doc IDs."""
    if not query_text.strip():
        return []

    if model == "boolean":
        try:
            results = boolean_search(
                query_text,
                index,
                docs_by_id,
                use_stemmer=index.use_stemmer,
            )
        except ValueError:
            return []
        # D11: Boolean results already ordered by ascending doc_id; reinforce explicitly.
        return sorted(r.doc.doc_id for r in results)

    if model == "tfidf":
        results = search_tfidf(
            query_text,
            index,
            docs_by_id,
            use_stemmer=index.use_stemmer,
            expand_synonyms=True,
            limit=None,
        )
        return [r.doc.doc_id for r in results]

    if model == "bm25":
        results = search_bm25(
            query_text,
            index,
            docs_by_id,
            use_stemmer=index.use_stemmer,
            expand_synonyms=True,
            limit=None,
        )
        return [r.doc.doc_id for r in results]

    raise ValueError(f"Unsupported retrieval model: {model!r}")


def evaluate_models(
    queries_path: Path,
    qrels_path: Path,
    index: InvertedIndexProtocol,
    docs_by_id: dict[str, ProcedureDoc],
    k: int = 5,
) -> EvaluationReport:
    """Evaluate Boolean, TF-IDF, and BM25 models in Pure IR mode (D12).

    Reads benchmark queries and graded qrels from disk, computes per-query
    metrics, macro-averaged summary statistics, and 11-point interpolated
    precision-recall curves for all three models, and populates ``query_texts``,
    ``retrieved``, and ``relevant`` for downstream failure analysis.
    """
    queries = _load_queries(queries_path)
    qrels = _load_qrels(qrels_path)

    per_query: dict[str, dict[str, QueryMetrics]] = {m: {} for m in _MODEL_ORDER}
    retrieved_map: dict[str, dict[str, list[str]]] = {m: {} for m in _MODEL_ORDER}
    pr_accum: dict[str, list[float]] = {
        m: [0.0] * len(_RECALL_LEVELS) for m in _MODEL_ORDER
    }

    query_texts: dict[str, str] = {}
    relevant_map: dict[str, list[str]] = {}
    evaluated_count = 0

    for item in queries:
        qid = str(item.get("query_id", "")).strip()
        q_text = str(item.get("text", "")).strip()
        if not qid:
            continue

        query_texts[qid] = q_text
        grades_for_q = qrels.get(qid, {})
        rel_ids = {did for did, rel in grades_for_q.items() if rel > 0}
        relevant_map[qid] = sorted(rel_ids)
        evaluated_count += 1

        for model in _MODEL_ORDER:
            ret_ids = _run_model_pure_ir(model, q_text, index, docs_by_id)
            retrieved_map[model][qid] = ret_ids

            metrics_dict = compute_query_metrics(
                ret_ids,
                rel_ids,
                k=k,
                grades=grades_for_q if grades_for_q else None,
            )
            per_query[model][qid] = QueryMetrics(
                k=k,
                precision_at_k=metrics_dict["precision_at_k"],
                recall=metrics_dict["recall"],
                f1=metrics_dict["f1"],
                average_precision=metrics_dict["average_precision"],
                ndcg_at_k=metrics_dict["ndcg_at_k"],
            )

            interp_precs = _interpolated_pr_points(ret_ids, rel_ids)
            for idx, val in enumerate(interp_precs):
                pr_accum[model][idx] += val

    summary: dict[str, dict[str, float]] = {}
    pr_curves: dict[str, list[tuple[float, float]]] = {}

    for model in _MODEL_ORDER:
        qmetrics_list = list(per_query[model].values())
        count = len(qmetrics_list)
        if count > 0:
            summary[model] = {
                "P@K": sum(m.precision_at_k for m in qmetrics_list) / count,
                "Recall": sum(m.recall for m in qmetrics_list) / count,
                "F1": sum(m.f1 for m in qmetrics_list) / count,
                "MAP": sum(m.average_precision for m in qmetrics_list) / count,
                "NDCG@K": sum(m.ndcg_at_k for m in qmetrics_list) / count,
            }
            pr_curves[model] = [
                (level, pr_accum[model][idx] / evaluated_count)
                for idx, level in enumerate(_RECALL_LEVELS)
            ]
        else:
            summary[model] = {
                "P@K": 0.0,
                "Recall": 0.0,
                "F1": 0.0,
                "MAP": 0.0,
                "NDCG@K": 0.0,
            }
            pr_curves[model] = [(level, 0.0) for level in _RECALL_LEVELS]

    return EvaluationReport(
        k=k,
        per_query=per_query,
        summary=summary,
        pr_curves=pr_curves,
        query_texts=query_texts,
        retrieved=retrieved_map,
        relevant=relevant_map,
    )


def _diagnose_failure_reason(
    model: str,
    query_text: str,
    metrics: QueryMetrics,
    retrieved_ids: list[str],
    relevant_ids: list[str],
) -> str:
    """Produce a concise, actionable failure diagnosis for ``FailureCase``."""
    if not relevant_ids:
        return "No relevant ground-truth documents labeled in qrels"

    has_franco = bool(_FRANCO_TOKEN_RE.search(query_text))

    if not retrieved_ids:
        if model == "boolean":
            return "Boolean conjunction too strict — zero documents matched"
        if has_franco:
            return "Zero matches — possible unmapped Franco-Arabic term or synonym"
        return "Zero matches — vocabulary mismatch or unmapped synonym"

    if metrics.recall == 0.0:
        if has_franco:
            return "No relevant documents retrieved — unmapped Franco-Arabic or synonym gap"
        return "No relevant documents retrieved — vocabulary mismatch or unmapped synonym"

    if metrics.recall < 0.5 and metrics.precision_at_k < 0.4:
        if model == "boolean":
            return "Strict Boolean query caused low recall and noisy matches"
        return "Low term overlap — both recall and top-K precision below threshold"

    if metrics.recall < 0.5:
        if model == "boolean":
            return "Boolean operator conjunction missed relevant procedures"
        return "Partial vocabulary mismatch — possible unmapped synonym or stemmer over-stripping"

    return "Relevant procedures ranked below top-K — low discriminative term weighting"


def analyze_failures(report: EvaluationReport) -> list[FailureCase]:
    """Flag underperforming queries (``P@K < 0.4`` or ``Recall < 0.5``) with diagnostics.

    Returns a deterministically sorted list of ``FailureCase`` records with
    populated ``query_text``, ``missed_doc_ids``, and diagnostic ``reason``.
    """
    failures: list[FailureCase] = []

    for model in sorted(report.per_query.keys()):
        model_queries = report.per_query[model]
        model_retrieved = report.retrieved.get(model, {})

        for qid in sorted(model_queries.keys()):
            qm = model_queries[qid]
            if not (qm.precision_at_k < 0.4 or qm.recall < 0.5):
                continue

            q_text = report.query_texts.get(qid, "")
            rel_ids = list(report.relevant.get(qid, []))
            ret_ids = list(model_retrieved.get(qid, []))
            ret_set = set(ret_ids)

            # Missed altogether first; if all were retrieved below cutoff K, report missed top-K.
            missed = sorted(d for d in rel_ids if d not in ret_set)
            if not missed and rel_ids and report.k > 0:
                top_k_set = set(ret_ids[: report.k])
                missed = sorted(d for d in rel_ids if d not in top_k_set)

            reason = _diagnose_failure_reason(model, q_text, qm, ret_ids, rel_ids)
            failures.append(
                FailureCase(
                    query_id=qid,
                    model=model,
                    query_text=q_text,
                    precision_at_k=qm.precision_at_k,
                    recall=qm.recall,
                    missed_doc_ids=missed,
                    reason=reason,
                )
            )

    return failures