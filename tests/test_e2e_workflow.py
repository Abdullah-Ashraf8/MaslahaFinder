"""End-to-end integration tests for MaslahaFinder (Issue #19)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication, QTabWidget

import main as app_main
from core.indexer import corpus_fingerprint
from ui.main_window import MainWindow
from core.models import PrerequisiteChain
from core.paths import get_resource_path, user_data_path
from retrieval.engine import refine_with_feedback, run_query, trace_run_query
from retrieval.prerequisite_resolver import (
    resolve_prerequisite_chain,
    trace_prerequisite_chain,
)
from retrieval.wallet_ranker import load_wallet, save_wallet
from ui.exporters import export_checklist_pdf
from ui.prerequisite_view import PrerequisiteView
from ui.search_view import SearchView
from ui.wallet_panel import WalletPanel


@pytest.fixture
def qapp() -> QApplication:
    """Return the active offscreen QApplication instance."""
    existing = QApplication.instance()
    if isinstance(existing, QApplication):
        return existing
    return QApplication([])


def test_index_cache_cold_build_and_warm_load_under_1s(tmp_user_dir: Path) -> None:
    """First run builds and caches index_cache.json; warm load completes in < 1 s."""
    cache_file = user_data_path("index_cache.json")
    assert not cache_file.exists()

    cold_index, cold_docs, cold_tax = app_main.load_or_build_index(cache_path=cache_file)
    assert cache_file.is_file()
    assert cold_index.stats.num_docs >= 50
    raw = cache_file.read_text(encoding="utf-8")
    assert isinstance(json.loads(raw), dict)
    assert any("\u0600" <= ch <= "\u06ff" for ch in raw)

    t0 = time.perf_counter()
    warm_index, _docs, _tax = app_main.load_or_build_index(cache_path=cache_file)
    assert time.perf_counter() - t0 < 1.0
    assert warm_index.fingerprint == cold_index.fingerprint
    assert warm_index.stats.num_docs == cold_index.stats.num_docs
    assert warm_index.stats.vocab_size == cold_index.stats.vocab_size


def test_corrupted_index_cache_recovers_gracefully(tmp_user_dir: Path) -> None:
    cache_file = user_data_path("index_cache.json")
    cache_file.write_text("{corrupted json!!!", encoding="utf-8")
    rebuilt, _d, _t = app_main.load_or_build_index(cache_path=cache_file)
    assert rebuilt.stats.num_docs >= 50
    reloaded, _d2, _t2 = app_main.load_or_build_index(cache_path=cache_file)
    assert reloaded.stats.num_docs == rebuilt.stats.num_docs


def _copy_corpus(tmp_path: Path) -> Path:
    import shutil

    dst = tmp_path / "corpus"
    shutil.copytree(get_resource_path("data/corpus"), dst, ignore=shutil.ignore_patterns("eval"))
    return dst


def test_p0_4_content_change_with_same_doc_count_invalidates_cache(tmp_path: Path) -> None:
    corpus = _copy_corpus(tmp_path)
    cache = tmp_path / "cache.json"
    idx1, docs1, tax1 = app_main.load_or_build_index(corpus_dir=corpus, cache_path=cache)

    procedures = corpus / "procedures.json"
    data = json.loads(procedures.read_text(encoding="utf-8"))
    records = data if isinstance(data, list) else next(v for v in data.values() if isinstance(v, list))
    records[0]["title_en"] = "ZZZUNIQUECACHESENTINEL Title"
    procedures.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    idx2, docs2, tax2 = app_main.load_or_build_index(corpus_dir=corpus, cache_path=cache)
    assert len(docs2) == len(docs1)
    assert idx2.fingerprint != idx1.fingerprint
    assert idx2.fingerprint == corpus_fingerprint(docs2, tax2, True)
    by_id = {d.doc_id: d for d in docs2}
    hits = run_query("zzzuniquecachesentinel", idx2, by_id, model="bm25")
    assert hits and hits[0].doc.doc_id == records[0]["doc_id"]


def test_p0_4_taxonomy_change_invalidates_cache(tmp_path: Path) -> None:
    corpus = _copy_corpus(tmp_path)
    cache = tmp_path / "cache.json"
    idx1, _d, _t = app_main.load_or_build_index(corpus_dir=corpus, cache_path=cache)
    tax_path = corpus / "doc_taxonomy.json"
    raw = tax_path.read_text(encoding="utf-8")
    tax_path.write_text(raw.replace('"name_en": "', '"name_en": "Zq ', 1), encoding="utf-8")
    idx2, _d2, _t2 = app_main.load_or_build_index(corpus_dir=corpus, cache_path=cache)
    assert idx2.fingerprint != idx1.fingerprint


def _make_window(qapp: QApplication) -> tuple[MainWindow, dict, tuple]:
    index, docs, taxonomy = app_main.load_or_build_index()
    window = MainWindow()
    views = app_main.wire_main_window(window, index, docs, taxonomy)
    return window, views, (index, docs, taxonomy)


def test_warm_window_startup_under_5s_and_all_tabs_wired(qapp: QApplication, tmp_user_dir: Path) -> None:
    app_main.load_or_build_index()  # warm the cache
    t0 = time.perf_counter()
    window, views, _data = _make_window(qapp)
    window.show()
    qapp.processEvents()
    try:
        assert time.perf_counter() - t0 < 5.0
        assert window.isVisible()
        tabs = window.findChild(QTabWidget)
        assert tabs is not None
        assert tabs.count() == 3
        for i in range(tabs.count()):
            assert "&" not in tabs.tabText(i)
        assert isinstance(views["search"], SearchView)
        assert isinstance(views["wallet"], WalletPanel)
        assert isinstance(views["prerequisites"], PrerequisiteView)
    finally:
        window.close()
        qapp.processEvents()


def test_utf8_exception_hook_logs_arabic_without_encoding_error(tmp_user_dir: Path) -> None:
    crash_log = user_data_path("crash.log")
    app_main.install_utf8_exception_hook(log_path=crash_log)
    try:
        arabic_msg = "خطأ تجريبي في استخراج صحيفة الحالة الجنائية — وزارة الداخلية"
        try:
            raise RuntimeError(arabic_msg)
        except RuntimeError as exc:
            sys.excepthook(type(exc), exc, exc.__traceback__)
        log_content = crash_log.read_text(encoding="utf-8")
        assert "RuntimeError" in log_content and arabic_msg in log_content
    finally:
        app_main.restore_utf8_exception_hook()


def test_three_tabs_synchronized_via_wallet_changed(qapp: QApplication, tmp_user_dir: Path) -> None:
    window, views, (_index, _docs, taxonomy) = _make_window(qapp)
    window.show()
    try:
        wallet: WalletPanel = views["wallet"]
        doc_id = next(iter(taxonomy))
        wallet.checkboxes[doc_id].setChecked(True)
        qapp.processEvents()
        assert views["search"].owned_doc_ids == {doc_id}
        assert views["prerequisites"].owned_doc_ids == {doc_id}
        assert load_wallet(user_data_path("wallet_state.json")) == {doc_id}
    finally:
        window.close()
        qapp.processEvents()


def test_p0_2_clicking_every_result_populates_prerequisite_tab(qapp: QApplication, tmp_user_dir: Path) -> None:
    window, views, (_i, docs, _t) = _make_window(qapp)
    window.show()
    try:
        for doc in docs:
            views["search"].procedure_selected.emit(doc)
            assert views["prerequisites"].current_chain is not None, doc.doc_id
            assert not window.error_banner.isVisible()
    finally:
        window.close()


def test_e2e_journey_franco_wallet_chain_rocchio_pdf_export(
    qapp: QApplication,
    tmp_user_dir: Path,
    tmp_path: Path,
) -> None:
    """E2E journey: Franco 'tagneed' -> wallet toggle -> chain -> Rocchio -> PDF export."""
    window, views, (index, docs, taxonomy) = _make_window(qapp)
    window.show()
    qapp.processEvents()

    try:
        docs_by_id = {d.doc_id: d for d in docs}
        wallet_path = user_data_path("wallet_state.json")

        # 1. Franco-Arabic query ("tagneed" -> "تجنيد")
        initial_results = run_query(
            "tagneed",
            index,
            docs_by_id,
            model="bm25",
            owned_doc_ids=set(),
            beta=0.3,
        )
        assert len(initial_results) > 0
        target_result = initial_results[0]
        target_proc = target_result.doc
        assert target_result.ir_score > 0.0
        assert (
            "تجنيد" in target_proc.title_ar
            or "military" in target_proc.title_en.lower()
            or "تجنيد" in " ".join(target_result.matched_terms)
        )

        # 2. Wallet toggle: mark one required document as owned and persist
        req_docs = [d for d in target_proc.required_doc_ids if d in taxonomy]
        assert len(req_docs) >= 1
        toggled_doc_id = req_docs[0]
        owned_docs = {toggled_doc_id}
        save_wallet(wallet_path, owned_docs)
        assert load_wallet(wallet_path) == owned_docs

        wallet_panel: WalletPanel = views["wallet"]
        wallet_panel.checkboxes[toggled_doc_id].setChecked(True)
        qapp.processEvents()
        assert wallet_panel.owned_doc_ids == owned_docs

        boosted_results = run_query(
            "tagneed",
            index,
            docs_by_id,
            model="bm25",
            owned_doc_ids=owned_docs,
            beta=0.3,
        )
        boosted_target = next(
            r for r in boosted_results if r.doc.doc_id == target_proc.doc_id
        )
        assert toggled_doc_id in boosted_target.owned_doc_ids
        assert boosted_target.readiness_score > target_result.readiness_score

        # 3. Prerequisite chain resolution with owned document pruned
        chain = resolve_prerequisite_chain(target_proc, owned_docs, taxonomy, docs_by_id)
        assert isinstance(chain, PrerequisiteChain)
        assert chain.cycle_detected is False
        assert toggled_doc_id not in chain.missing_doc_ids
        assert chain.total_estimated_days <= chain.total_sequential_days
        assert chain.total_estimated_fee_egp >= 0.0

        chain_trace = list(
            trace_prerequisite_chain(target_proc, owned_docs, taxonomy, docs_by_id)
        )
        assert len(chain_trace) >= 1
        assert chain_trace[0].step_index == 0

        # 4. Rocchio relevance feedback
        non_relevant_candidates = [
            doc_id for doc_id in docs_by_id if doc_id != target_proc.doc_id
        ]
        assert len(non_relevant_candidates) >= 1
        non_rel_id = non_relevant_candidates[-1]

        refined_results, term_deltas = refine_with_feedback(
            "tagneed",
            index,
            docs_by_id,
            relevant_doc_ids=[target_proc.doc_id],
            non_relevant_doc_ids=[non_rel_id],
        )
        assert len(refined_results) > 0
        assert refined_results[0].doc.doc_id == target_proc.doc_id
        assert len(term_deltas) > 0

        # 5. PDF checklist export
        pdf_out = tmp_path / "tagneed_checklist.pdf"
        written_pdf = export_checklist_pdf(target_proc, chain, taxonomy, pdf_out)
        assert written_pdf == pdf_out
        assert pdf_out.is_file()
        assert pdf_out.stat().st_size > 500
        assert pdf_out.read_bytes().startswith(b"%PDF-")

        # Ensure bundled resource path resolution remains intact
        assert get_resource_path("data/corpus/procedures.json").is_file()
    finally:
        window.close()
        qapp.processEvents()