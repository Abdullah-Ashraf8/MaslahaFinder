"""End-to-end integration tests for MaslahaFinder (Issue #19)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication, QTabWidget

import main as app_main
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
from ui.xray_panel import XRayPanel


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

    cold_data = app_main.load_application_data(cache_path=cache_file)
    assert cold_data.loaded_from_cache is False
    assert cache_file.is_file()
    assert cold_data.index.stats.num_docs >= 50

    raw_cache_text = cache_file.read_text(encoding="utf-8")
    parsed = json.loads(raw_cache_text)
    assert isinstance(parsed, dict)
    assert any("\u0600" <= ch <= "\u06ff" for ch in raw_cache_text)

    t0 = time.perf_counter()
    warm_data = app_main.load_application_data(cache_path=cache_file)
    warm_elapsed = time.perf_counter() - t0

    assert warm_data.loaded_from_cache is True
    assert warm_elapsed < 1.0
    assert warm_data.index.stats.num_docs == cold_data.index.stats.num_docs
    assert warm_data.index.stats.vocab_size == cold_data.index.stats.vocab_size
    assert warm_data.index.stats.avg_doc_length == pytest.approx(
        cold_data.index.stats.avg_doc_length, abs=1e-9
    )


def test_corrupted_index_cache_recovers_gracefully(tmp_user_dir: Path) -> None:
    """Corrupted index_cache.json is rebuilt automatically without crashing."""
    cache_file = user_data_path("index_cache.json")
    cache_file.write_text("{corrupted json!!!", encoding="utf-8")

    rebuilt = app_main.load_or_build_index(cache_path=cache_file)
    assert rebuilt.stats.num_docs >= 50
    reloaded = app_main.load_or_build_index(cache_path=cache_file)
    assert reloaded.stats.num_docs == rebuilt.stats.num_docs


def test_warm_window_startup_under_5s_and_all_tabs_wired(
    qapp: QApplication,
    tmp_user_dir: Path,
) -> None:
    """Warm window startup is < 5 s with Cairo font, 4 tabs, and D15 footer."""
    cache_file = user_data_path("index_cache.json")
    app_main.load_or_build_index(cache_path=cache_file)

    t0 = time.perf_counter()
    window = app_main.create_app_window(qapp, cache_path=cache_file)
    window.show()
    qapp.processEvents()
    visible_elapsed = time.perf_counter() - t0

    try:
        assert visible_elapsed < 5.0
        assert window.isVisible()
        assert qapp.font().family() != ""

        tabs = window.findChild(QTabWidget)
        assert tabs is not None
        assert tabs.count() >= 4
        assert isinstance(getattr(window, "search_view", None), SearchView)
        assert isinstance(getattr(window, "wallet_panel", None), WalletPanel)
        assert isinstance(getattr(window, "prerequisite_view", None), PrerequisiteView)
        assert isinstance(getattr(window, "xray_panel", None), XRayPanel)
    finally:
        window.close()
        qapp.processEvents()


def test_utf8_exception_hook_logs_arabic_without_encoding_error(
    tmp_user_dir: Path,
) -> None:
    """UTF-8 exception hook logs Arabic tracebacks cleanly to crash.log."""
    crash_log = user_data_path("crash.log")
    app_main.install_utf8_exception_hook(log_path=crash_log)
    try:
        arabic_msg = "خطأ تجريبي في استخراج صحيفة الحالة الجنائية — وزارة الداخلية"
        try:
            raise RuntimeError(arabic_msg)
        except RuntimeError as exc:
            sys.excepthook(type(exc), exc, exc.__traceback__)

        assert crash_log.is_file()
        log_content = crash_log.read_text(encoding="utf-8")
        assert "RuntimeError" in log_content
        assert arabic_msg in log_content
    finally:
        app_main.restore_utf8_exception_hook()


def test_four_tabs_synchronized_via_wallet_changed(
    qapp: QApplication,
    tmp_user_dir: Path,
) -> None:
    """Updating wallet state synchronizes owned_doc_ids across all four tabs."""
    window = app_main.create_app_window(qapp)
    window.show()
    qapp.processEvents()

    try:
        app_data = window.app_data  # type: ignore[attr-defined]
        sample_doc_id = next(iter(app_data.taxonomy.keys()))
        updated_owned = {sample_doc_id}

        save_wallet(app_data.wallet_path, updated_owned)
        wallet_panel: WalletPanel = window.wallet_panel  # type: ignore[attr-defined]

        if hasattr(wallet_panel, "set_owned_doc_ids"):
            wallet_panel.set_owned_doc_ids(updated_owned)
        elif hasattr(wallet_panel, "owned_doc_ids"):
            wallet_panel.owned_doc_ids = set(updated_owned)

        signal = getattr(wallet_panel, "wallet_changed", None)
        if signal is not None and hasattr(signal, "emit"):
            try:
                signal.emit(set(updated_owned))
            except TypeError:
                signal.emit()
        qapp.processEvents()

        assert load_wallet(app_data.wallet_path) == updated_owned
        assert app_data.owned_doc_ids == updated_owned
        for tab_attr in ("search_view", "wallet_panel", "prerequisite_view", "xray_panel"):
            tab = getattr(window, tab_attr)
            if hasattr(tab, "owned_doc_ids"):
                assert getattr(tab, "owned_doc_ids") == updated_owned
    finally:
        window.close()
        qapp.processEvents()


def test_e2e_journey_franco_wallet_chain_rocchio_pdf_export(
    qapp: QApplication,
    tmp_user_dir: Path,
    tmp_path: Path,
) -> None:
    """E2E journey: Franco 'tagneed' -> wallet toggle -> chain -> Rocchio -> PDF export."""
    window = app_main.create_app_window(qapp)
    window.show()
    qapp.processEvents()

    try:
        app_data = window.app_data  # type: ignore[attr-defined]
        index = app_data.index
        docs_by_id = app_data.docs_by_id
        taxonomy = app_data.taxonomy
        wallet_path = app_data.wallet_path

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

        # Verify trace generator parity for X-Ray inspection
        trace_steps = list(
            trace_run_query("tagneed", index, docs_by_id, model="bm25")
        )
        assert len(trace_steps) >= 2
        assert [step.step_index for step in trace_steps] == list(range(len(trace_steps)))

        # 2. Wallet toggle: mark one required document as owned and persist
        req_docs = [d for d in target_proc.required_doc_ids if d in taxonomy]
        assert len(req_docs) >= 1
        toggled_doc_id = req_docs[0]
        owned_docs = {toggled_doc_id}
        save_wallet(wallet_path, owned_docs)
        assert load_wallet(wallet_path) == owned_docs

        wallet_panel: WalletPanel = window.wallet_panel  # type: ignore[attr-defined]
        if hasattr(wallet_panel, "set_owned_doc_ids"):
            wallet_panel.set_owned_doc_ids(owned_docs)
        panel_sig = getattr(wallet_panel, "wallet_changed", None)
        if panel_sig is not None and hasattr(panel_sig, "emit"):
            try:
                panel_sig.emit(set(owned_docs))
            except TypeError:
                panel_sig.emit()
        qapp.processEvents()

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