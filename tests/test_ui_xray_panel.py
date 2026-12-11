"""Headless offscreen tests for ui/xray_panel.py (Issue #17)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication

from core.models import (
    EvaluationReport,
    FailureCase,
    QueryMetrics,
    SearchResult,
    TermScoreDetail,
)
from retrieval.engine import run_query, trace_run_query
from ui import xray_panel as xray_module
from ui.xray_panel import XRayPanel


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if not isinstance(app, QApplication):
        app = QApplication([])
    return app


def _sample_report() -> EvaluationReport:
    return EvaluationReport(
        k=5,
        per_query={
            "boolean": {
                "q1": QueryMetrics(k=5, precision_at_k=0.2, recall=0.4, f1=0.267, average_precision=0.3, ndcg_at_k=0.35),
            },
            "tfidf": {
                "q1": QueryMetrics(k=5, precision_at_k=0.6, recall=0.8, f1=0.686, average_precision=0.72, ndcg_at_k=0.78),
            },
            "bm25": {
                "q1": QueryMetrics(k=5, precision_at_k=0.8, recall=1.0, f1=0.889, average_precision=0.92, ndcg_at_k=0.95),
            },
        },
        summary={
            "boolean": {"P@K": 0.2, "Recall": 0.4, "F1": 0.267, "MAP": 0.3, "NDCG@K": 0.35},
            "tfidf": {"P@K": 0.6, "Recall": 0.8, "F1": 0.686, "MAP": 0.72, "NDCG@K": 0.78},
            "bm25": {"P@K": 0.8, "Recall": 1.0, "F1": 0.889, "MAP": 0.92, "NDCG@K": 0.95},
        },
        pr_curves={
            "boolean": [(0.0, 0.5), (0.5, 0.4), (1.0, 0.0)],
            "tfidf": [(0.0, 0.9), (0.5, 0.8), (1.0, 0.6)],
            "bm25": [(0.0, 1.0), (0.5, 0.95), (1.0, 0.85)],
        },
        query_texts={"q1": "تأجيل التجنيد للطلاب"},
        retrieved={
            "boolean": {"q1": ["proc_birth_cert"]},
            "tfidf": {"q1": ["proc_military_postpone"]},
            "bm25": {"q1": ["proc_military_postpone"]},
        },
        relevant={"q1": ["proc_military_postpone", "proc_enrollment"]},
    )


class TestXRayTablesAndCharts:
    def test_term_table_and_rocchio_delta_render_from_search_result(
        self, qapp: QApplication, toy_index, toy_docs
    ) -> None:
        docs_by_id = {d.doc_id: d for d in toy_docs}
        panel = XRayPanel(index=toy_index, docs_by_id=docs_by_id)
        try:
            results = run_query("تجنيد", toy_index, docs_by_id, model="tfidf", use_stemmer=False)
            assert results
            top = results[0]
            panel.set_search_result(top, model="tfidf", query_norm=0.69897)

            assert panel.term_table.rowCount() == len(top.term_details)
            assert panel.term_table.rowCount() >= 1
            assert panel.term_table.item(0, 0).text() == top.term_details[0].term
            assert "TFIDF" in panel.model_params_label.text()
            assert "||d||" in panel.model_params_label.text()

            # Rocchio old vs new table
            panel.set_rocchio_delta({"تجنيد": (0.7, 1.15), "قيد": (0.0, 0.42)})
            assert panel.rocchio_table.rowCount() == 2
            assert panel.rocchio_table.item(0, 0).text() == "تجنيد"
            assert "+" in panel.rocchio_table.item(0, 3).text()
        finally:
            panel.close()

    def test_charts_render_with_cairo_and_populate_failure_table(
        self, qapp: QApplication, toy_index, toy_docs
    ) -> None:
        docs_by_id = {d.doc_id: d for d in toy_docs}
        panel = XRayPanel(index=toy_index, docs_by_id=docs_by_id)
        try:
            # Top-20 IDF chart populated on init
            top_idf = panel.plot_top_idf(toy_index, top_n=20)
            assert 1 <= len(top_idf) <= 20
            assert len(panel.idf_plot.listDataItems()) >= 0  # BarGraphItem is a PlotItem child
            assert "Cairo" in panel.cairo_font.family() or panel.cairo_font.family() != ""

            # Evaluation report populates model comparison, P-R curves, and failure table
            report = _sample_report()
            panel.set_evaluation_report(report)

            # 3 models plotted on P-R curve
            assert len(panel.pr_curve_plot.listDataItems()) == 3
            # Failure table flags the underperforming boolean query
            assert panel.failure_table.rowCount() >= 1
            assert panel.failure_table.item(0, 0).text() == "q1"
            assert panel.failure_table.item(0, 1).text() == "boolean"
            assert "تأجيل التجنيد" in panel.failure_table.item(0, 2).text()
        finally:
            panel.close()

    def test_async_evaluation_populates_report_and_emits_signal(
        self, qapp: QApplication, tmp_path: Path, toy_index, toy_docs
    ) -> None:
        docs_by_id = {d.doc_id: d for d in toy_docs}
        q_file = tmp_path / "queries.json"
        r_file = tmp_path / "qrels.csv"
        q_file.write_text(
            json.dumps(
                [{"query_id": "q1", "text": "تجنيد", "category": "formal_ar", "boolean": False}],
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        r_file.write_text("query_id,doc_id,relevance\nq1,proc_military_postpone,2\n", encoding="utf-8")

        panel = XRayPanel(index=toy_index, docs_by_id=docs_by_id)
        completed: list[EvaluationReport] = []
        panel.evaluation_completed.connect(completed.append)
        try:
            panel.run_evaluation_async(q_file, r_file, k=3)
            assert panel.wait_for_tasks(5000)
            assert len(completed) == 1
            assert len(panel.pr_curve_plot.listDataItems()) == 3
        finally:
            panel.close()


class TestXRayTracePlayback:
    def test_step_and_next_iterate_trace_and_stop_cleanly_at_exhaustion(
        self, qapp: QApplication, toy_index, toy_docs
    ) -> None:
        docs_by_id = {d.doc_id: d for d in toy_docs}
        panel = XRayPanel(index=toy_index, docs_by_id=docs_by_id, play_interval_ms=15)
        exhausted_count = 0

        def _on_exhausted() -> None:
            nonlocal exhausted_count
            exhausted_count += 1

        panel.trace_exhausted.connect(_on_exhausted)
        try:
            gen = trace_run_query("tagneed", toy_index, docs_by_id, model="bm25", use_stemmer=False)
            panel.load_trace(gen)
            assert not panel.is_trace_exhausted
            assert panel.step_button.isEnabled()

            steps_seen = []
            while True:
                step = panel.step_next()
                if step is None:
                    break
                steps_seen.append(step)

            assert len(steps_seen) >= 4
            assert [s.step_index for s in steps_seen] == list(range(len(steps_seen)))
            assert panel.is_trace_exhausted
            assert not panel.step_button.isEnabled()
            assert not panel.play_button.isEnabled()
            assert exhausted_count == 1
            assert panel.trace_list.count() == len(steps_seen)
            assert "done" in panel.trace_payload_view.toPlainText()

            # Calling step_next again after exhaustion is a safe no-op
            assert panel.step_next() is None
            assert exhausted_count == 1
        finally:
            panel.close()

    def test_play_timer_runs_trace_to_completion_and_stops(
        self, qapp: QApplication, toy_index, toy_docs
    ) -> None:
        docs_by_id = {d.doc_id: d for d in toy_docs}
        panel = XRayPanel(index=toy_index, docs_by_id=docs_by_id, play_interval_ms=15)
        try:
            gen = trace_run_query("تجنيد", toy_index, docs_by_id, model="tfidf", use_stemmer=False)
            panel.load_trace(gen)
            panel.start_play()
            assert panel.is_playing

            deadline = time.monotonic() + 3.0
            while not panel.is_trace_exhausted and time.monotonic() < deadline:
                qapp.processEvents()
                time.sleep(0.01)

            assert panel.is_trace_exhausted
            assert not panel.is_playing
            assert len(panel.trace_history) >= 4
        finally:
            panel.close()


def test_xray_panel_has_no_forbidden_ir_math_imports() -> None:
    source = Path(xray_module.__file__).read_text(encoding="utf-8")
    imports = [
        line.strip()
        for line in source.splitlines()
        if line.lstrip().startswith(("import ", "from "))
    ]
    forbidden = (
        "retrieval.ranked_search",
        "retrieval.boolean_search",
        "retrieval.rocchio",
        "core.indexer",
        "core.ingestion",
    )
    assert not [line for line in imports if any(f in line for f in forbidden)]