"""My Documents Wallet persistence and readiness-aware re-ranker (Issue #9).

Implements binding decisions D11 and D13:
* UTF-8 JSON persistence with ``ensure_ascii=False`` and ISO-8601 ``updated_at`` metadata.
* Graceful fallback to an empty ``set()`` when ``wallet_state.json`` is missing or corrupted.
* Document readiness ratio ``R(d) = |D_req ∩ D_wallet| / |D_req|`` (``1.0`` when ``D_req`` is empty).
* Min-max normalization guard when ``max(ir) == min(ir)`` (``1.0`` if ``max > 0`` else ``0.0``).
* Linear readiness blend ``Final(q, d) = alpha * norm_ir + beta * R(d)`` sorted by
  ``(-final_score, doc_id)``.

Layer boundary: imports only Python standard library modules and ``core.models``.
"""

from __future__ import annotations

import dataclasses
import json
import math
from datetime import datetime, timezone
from pathlib import Path

from core.models import SearchResult

__all__ = [
    "load_wallet",
    "save_wallet",
    "apply_wallet_ranking",
]


def load_wallet(wallet_path: Path) -> set[str]:
    """Load owned canonical ``doc_id``s from ``wallet_path``.

    Returns an empty ``set()`` if the file does not exist, cannot be read,
    contains invalid JSON, or has a corrupted structure.
    """
    try:
        if not wallet_path.exists() or not wallet_path.is_file():
            return set()
        raw_text = wallet_path.read_text(encoding="utf-8")
        payload = json.loads(raw_text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError):
        return set()

    if not isinstance(payload, dict):
        return set()

    raw_ids = payload.get("owned_doc_ids")
    if not isinstance(raw_ids, list):
        return set()

    if not all(isinstance(item, str) for item in raw_ids):
        return set()

    return {item.strip() for item in raw_ids if item.strip()}


def save_wallet(wallet_path: Path, owned_doc_ids: set[str]) -> None:
    """Persist ``owned_doc_ids`` to ``wallet_path`` as UTF-8 JSON with ``updated_at``."""
    wallet_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_ids = sorted(
        {str(doc_id).strip() for doc_id in owned_doc_ids if str(doc_id).strip()}
    )
    payload = {
        "owned_doc_ids": cleaned_ids,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    wallet_path.write_text(serialized, encoding="utf-8")


def _partition_required_docs(
    required_doc_ids: list[str],
    owned_doc_ids: set[str],
) -> tuple[list[str], list[str], float]:
    """Compute ``(owned_list, missing_list, readiness_score)`` for a procedure."""
    seen: set[str] = set()
    ordered_unique_req: list[str] = []
    for req_id in required_doc_ids:
        if req_id not in seen:
            seen.add(req_id)
            ordered_unique_req.append(req_id)

    if not ordered_unique_req:
        return [], [], 1.0

    owned_list = [req_id for req_id in ordered_unique_req if req_id in owned_doc_ids]
    missing_list = [req_id for req_id in ordered_unique_req if req_id not in owned_doc_ids]
    readiness = len(owned_list) / len(ordered_unique_req)
    return owned_list, missing_list, readiness


def apply_wallet_ranking(
    results: list[SearchResult],
    owned_doc_ids: set[str],
    alpha: float = 0.7,
    beta: float = 0.3,
) -> list[SearchResult]:
    """Re-rank ``results`` by blending normalized IR scores with wallet readiness (D13).

    Formula:
        ``R(d) = |D_req ∩ D_wallet| / |D_req|`` (``1.0`` if ``D_req`` is empty)
        ``Final(q, d) = alpha * norm_ir + beta * R(d)``

    Min-max guard (D13):
        When ``max(ir) == min(ir)``, ``norm_ir = 1.0`` if ``max(ir) > 0`` else ``0.0``.
    """
    if not results:
        return []

    sanitized_scores = [
        float(res.ir_score) if math.isfinite(res.ir_score) else 0.0
        for res in results
    ]
    min_ir = min(sanitized_scores)
    max_ir = max(sanitized_scores)
    spread = max_ir - min_ir

    reranked: list[SearchResult] = []
    for res, ir_val in zip(results, sanitized_scores):
        if spread <= 0.0:
            norm_ir = 1.0 if max_ir > 0.0 else 0.0
        else:
            norm_ir = (ir_val - min_ir) / spread

        owned_list, missing_list, readiness = _partition_required_docs(
            res.doc.required_doc_ids,
            owned_doc_ids,
        )
        final_score = (alpha * norm_ir) + (beta * readiness)

        reranked.append(
            dataclasses.replace(
                res,
                readiness_score=readiness,
                final_score=final_score,
                owned_doc_ids=owned_list,
                missing_doc_ids=missing_list,
            )
        )

    reranked.sort(key=lambda r: (-r.final_score, r.doc.doc_id))
    return reranked