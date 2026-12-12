"""Regression tests for the 2026-12-12 end-to-end audit (P0-1, P0-3, P1-6, P1-9)."""

from __future__ import annotations

import unicodedata

import pytest

from core.indexer import build_index
from core.ingestion import load_corpus, load_taxonomy
from core.paths import get_resource_path
from retrieval.engine import (
    SearchFilters,
    filter_results,
    run_query,
    split_channel,
    suggest_query_correction,
)


@pytest.fixture(scope="module")
def corpus():
    root = get_resource_path("data/corpus")
    docs = load_corpus(root)
    taxonomy = load_taxonomy(root / "doc_taxonomy.json")
    index = build_index(docs, taxonomy, use_stemmer=True)
    return index, docs, {d.doc_id: d for d in docs}, taxonomy


def _ids(corpus, query: str, model: str = "bm25", k: int | None = None) -> list[str]:
    index, _docs, by_id, _tax = corpus
    ids = [r.doc.doc_id for r in run_query(query, index, by_id, model=model)]
    return ids[:k] if k else ids


# ------------------------------------------------------------------ P0-1
@pytest.mark.parametrize(
    ("query", "expected_any"),
    [
        ("renewal", {"proc_passport_renew", "proc_national_id_renew"}),
        ("criminal record", {"proc_criminal_record", "proc_criminal_record_bilingual"}),
        ("university enrollment", {"proc_uni_first_year_enrollment", "proc_uni_postgrad_enrollment"}),
        ("commercial register", {"proc_commercial_register"}),
        ("military service", {"proc_military_postpone_study", "proc_military_travel_permit"}),
        ("tagneed", {"proc_military_postpone_study", "proc_military_postpone"}),
        ("passport", {"proc_passport_renew", "proc_passport_first"}),
    ],
)
def test_p0_1_english_and_franco_queries_find_relevant_procedures(corpus, query, expected_any) -> None:
    assert expected_any & set(_ids(corpus, query, k=15)), query


def test_p0_1_birth_certificate_returns_birth_procedures_not_inheritance(corpus) -> None:
    top = _ids(corpus, "birth certificate", k=3)
    assert "proc_birth_cert_computerized" in top
    assert "proc_inheritance_declaration" not in top


def test_p0_1_travel_permit_ranks_military_travel_permit_first(corpus) -> None:
    assert _ids(corpus, "travel permit", k=1) == ["proc_military_travel_permit"]


def test_p0_1_english_word_never_matches_arabic_or(corpus) -> None:
    assert _ids(corpus, "cache") == []


def test_p0_1_nonsense_returns_nothing(corpus) -> None:
    assert _ids(corpus, "qqqqqqqq") == []


def test_p0_1_boolean_english_operators(corpus) -> None:
    assert "proc_passport_renew" in _ids(corpus, "passport AND renewal", model="boolean")


# ------------------------------------------------------------------ P0-3
def test_p0_3_duplicate_doc_id_prefers_clean_text(corpus) -> None:
    _idx, _docs, by_id, taxonomy = corpus
    doc = by_id["proc_supp_student_metro_card"]
    assert doc.title_ar == "استخراج اشتراك مترو الأنفاق للطلاب"
    assert "الشركة المصرية لإدارة وتشغيل المترو" in doc.authority


def test_p0_3_corpus_has_no_duplicates_or_corrupt_characters(corpus) -> None:
    _idx, docs, _by, _tax = corpus
    ids = [d.doc_id for d in docs]
    assert len(ids) == len(set(ids))
    for d in docs:
        for text in (d.title_ar, d.authority, d.fees_and_time, d.legal_basis, *d.steps):
            for ch in text:
                assert ch != "�", d.doc_id
                assert not unicodedata.category(ch).startswith("C") or ch in "\n\t\r", (d.doc_id, repr(ch))
                # Latin-extended mojibake such as DŽ / ƾ / ǁ never appears in clean Arabic text.
                assert not ("ƀ" <= ch <= "ɏ"), (d.doc_id, repr(ch))


def test_p0_3_required_docs_exist_in_taxonomy(corpus) -> None:
    _idx, docs, _by, taxonomy = corpus
    for d in docs:
        for req in d.required_doc_ids:
            assert req in taxonomy, (d.doc_id, req)


# ------------------------------------------------------------------ P1-6
def test_p1_6_latin_typo_corrects_to_english_not_arabic(corpus) -> None:
    index, *_ = corpus
    corrected, repl = suggest_query_correction("pasport", index)
    assert corrected == "passport" and repl == {"pasport": "passport"}


def test_p1_6_boolean_operators_are_not_corrected(corpus) -> None:
    index, *_ = corpus
    corrected, repl = suggest_query_correction("passport AND (", index)
    assert corrected is None and repl == {}


def test_p1_6_pasport_search_returns_passport_procedures(corpus) -> None:
    top = _ids(corpus, "pasport", k=5)
    assert any("passport" in i for i in top)
    assert "proc_uni_military_education_course" not in top


# ------------------------------------------------------------------ P1-9
def test_p1_9_split_channel_is_order_independent() -> None:
    assert split_channel("In-Person / Digital Egypt") == split_channel("Digital Egypt / In-Person")


def test_p1_9_compound_channel_filter_matches_either_stored_order(corpus) -> None:
    index, _docs, by_id, _tax = corpus
    results = run_query("certificate", index, by_id, model="bm25")
    sel = filter_results(results, SearchFilters(channels=frozenset({"In-Person / Digital Egypt"})))
    assert sel, "compound selection must match docs that contain both components"
    for r in sel:
        parts = split_channel(r.doc.channel)
        assert {"In-Person", "Digital Egypt"} <= parts
    assert len(sel) <= len(filter_results(results, SearchFilters(channels=frozenset({"In-Person"}))))


# ------------------------------------------------------------------ P2-1
def test_p2_1_pdf_export_has_no_nul_characters(corpus, tmp_path) -> None:
    fitz = pytest.importorskip("fitz")
    from PySide6.QtWidgets import QApplication

    from retrieval.prerequisite_resolver import resolve_prerequisite_chain
    from ui.exporters import export_checklist_pdf

    _app = QApplication.instance() or QApplication([])
    _idx, _docs, by_id, taxonomy = corpus
    proc = by_id["proc_birth_cert_computerized"]
    chain = resolve_prerequisite_chain(proc, set(), taxonomy, by_id)
    out = export_checklist_pdf(proc, chain, taxonomy, tmp_path / "c.pdf")
    text = "".join(page.get_text() for page in fitz.open(out))
    assert "\x00" not in text
    assert "[Missing]" in text
