"""Shared pytest fixtures for MaslahaFinder (Issue #21)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from core.models import DocTaxonomyItem, ProcedureDoc
from tests.fakes import FakeInvertedIndex

# Qt must never open real windows during tests (set before any Qt import).
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture
def toy_raw_data() -> dict:
    return json.loads((FIXTURES_DIR / "toy_corpus.json").read_text(encoding="utf-8"))


@pytest.fixture
def toy_docs(toy_raw_data: dict) -> list[ProcedureDoc]:
    return [ProcedureDoc.from_dict(p) for p in toy_raw_data["procedures"]]


@pytest.fixture
def toy_taxonomy(toy_raw_data: dict) -> dict[str, DocTaxonomyItem]:
    items = [DocTaxonomyItem.from_dict(t) for t in toy_raw_data["taxonomy"]]
    return {item.doc_id: item for item in items}


@pytest.fixture
def toy_index(toy_docs: list[ProcedureDoc]) -> FakeInvertedIndex:
    tokenized: dict[str, dict[str, list[str]]] = {}
    for doc in toy_docs:
        tokenized[doc.doc_id] = {
            "title": doc.title_ar.split() + [w.lower() for w in doc.title_en.split()],
            "required_docs": list(doc.required_doc_ids),
            "authority": doc.authority.split(),
            "steps": " ".join(doc.steps).split(),
            "fees_and_time": doc.fees_and_time.split(),
            "legal_basis": doc.legal_basis.split(),
        }
    return FakeInvertedIndex.from_tokens(tokenized)


@pytest.fixture
def tmp_user_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    user_dir = tmp_path / "user_data"
    user_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("MASLAHAFINDER_USER_DATA_DIR", str(user_dir))
    return user_dir