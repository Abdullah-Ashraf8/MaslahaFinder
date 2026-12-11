"""IR X-Ray Inspector: Term Score Breakdown, Rocchio Deltas, pyqtgraph Charts, and Trace Player.

Strictly UI-only: zero tokenization, stemming, or IR scoring logic. Consumes
precomputed ``SearchResult``, ``EvaluationReport``, ``FailureCase``, and ``TraceStep``
objects produced by ``retrieval.*``.
"""

from __future__ import annotations

import csv
import inspect
import json
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from core.models import (
    DocTaxonomyItem,
    EvaluationReport,
    FailureCase,
    InvertedIndexProtocol,
    ProcedureDoc,
    SearchResult,
    TraceStep,
)
from core.paths import get_resource_path
from retrieval.evaluator import analyze_failures, evaluate_models
from ui.main_window import load_cairo_font

__all__ = ["XRayPanel"]

_XRAY_STRINGS: dict[str, dict[str, str]] = {
    "ar": {
        "result_label": "النتيجة المعروضة:",
        "no_results_item": "لا توجد نتائج بحث نشطة بعد — ابحث أولاً أو شغّل التقييم",
        "run_eval_btn": "تشغيل التقييم القياسي (Run Evaluation Benchmark)",
        "tab_term_math": "تحليل الأوزان و Rocchio",
        "tab_charts": "الرسوم البيانية (IDF & P-R)",
        "tab_failures": "تحليل الإخفاقات (Failures)",
        "tab_trace": "مشغّل تتبع الخطوات (Trace Player)",
        "active_summary_empty": "نفّذ استعلام بحث في تبويب «البحث الذكي» لمزامنة درجات TF و DF و IDF تلقائياً هنا.",
        "active_summary_fmt": "النموذج: {model}  |  الاستعلام: «{query}»  |  درجة IR: {ir:.4f}  |  الجاهزية: {ready:.0%}  |  النتيجة النهائية: {final:.4f}",
        "term_section": "تفصيل درجات المصطلحات (TermScoreDetail)",
        "rocchio_section": "تحديثات أوزان Rocchio (قبل وبعد التغذية الراجعة)",
        "col_term": "المصطلح",
        "col_type": "النوع",
        "col_weight": "وزن التوسيع",
        "col_tf": "TF",
        "col_df": "DF",
        "col_idf": "IDF",
        "col_fields": "مساهمات الحقول",
        "col_score": "درجة المصطلح",
        "type_original": "أصلي",
        "type_synonym": "مرادف",
        "col_old_w": "الوزن السابق (q₀)",
        "col_new_w": "الوزن الجديد (qₘ)",
        "col_delta": "التغير (Δ)",
        "idf_chart_title": "أعلى 20 مصطلحاً دلالياً حسب قيمة IDF (بدون الأرقام المجردة)",
        "model_chart_title": "مقارنة أداء نماذج الاسترجاع (Boolean vs TF-IDF vs BM25)",
        "pr_chart_title": "منحنى الدقة والاسترجاع (Precision-Recall Curve)",
        "fail_qid": "رقم الاستعلام",
        "fail_model": "النموذج",
        "fail_query": "نص الاستعلام",
        "fail_pk": "P@K",
        "fail_recall": "Recall",
        "fail_missed": "الوثائق المفقودة",
        "fail_reason": "سبب الإخفاق التشخيصي",
        "trace_step_btn": "خطوة تالية (Step / Next)",
        "trace_play_btn": "تشغيل تلقائي (Play)",
        "trace_stop_btn": "إيقاف (Stop)",
        "trace_reset_btn": "إعادة الضبط",
        "trace_status_empty": "لا يوجد مسار تتبع محمّل حالياً.",
        "trace_status_fmt": "المسار: {label}  |  الخطوة المعروضة: {shown}  |  الحالة: {state}",
        "trace_running": "قيد التشغيل...",
        "trace_done": "اكتمل التتبع",
        "trace_ready": "جاهز للمتابعة",
        "col_step_idx": "#",
        "col_stage": "المرحلة",
        "col_desc": "وصف الخطوة",
    },
    "en": {
        "result_label": "Inspected Result:",
        "no_results_item": "No active search results yet — run a search or benchmark",
        "run_eval_btn": "Run Evaluation Benchmark",
        "tab_term_math": "Term Math & Rocchio",
        "tab_charts": "IDF & Benchmark Charts",
        "tab_failures": "Failure Analysis",
        "tab_trace": "Trace Player",
        "active_summary_empty": "Run a query in Smart Search to automatically stream TF, DF, IDF, and Rocchio metrics here.",
        "active_summary_fmt": "Model: {model}  |  Query: \"{query}\"  |  IR Score: {ir:.4f}  |  Readiness: {ready:.0%}  |  Final Score: {final:.4f}",
        "term_section": "Per-Term Score Breakdown (TermScoreDetail)",
        "rocchio_section": "Rocchio Query Vector Deltas (Before vs. After Feedback)",
        "col_term": "Term",
        "col_type": "Origin",
        "col_weight": "Exp. Weight",
        "col_tf": "TF",
        "col_df": "DF",
        "col_idf": "IDF",
        "col_fields": "Field Contributions",
        "col_score": "Term Score",
        "type_original": "Original",
        "type_synonym": "Synonym",
        "col_old_w": "Old Weight (q₀)",
        "col_new_w": "New Weight (qₘ)",
        "col_delta": "Delta (Δ)",
        "idf_chart_title": "Top 20 Domain Terms by IDF (Non-Numeric Tokens)",
        "model_chart_title": "Retrieval Model Benchmark Comparison (Boolean vs TF-IDF vs BM25)",
        "pr_chart_title": "Interpolated Precision-Recall Curve",
        "fail_qid": "Query ID",
        "fail_model": "Model",
        "fail_query": "Query Text",
        "fail_pk": "P@K",
        "fail_recall": "Recall",
        "fail_missed": "Missed Doc IDs",
        "fail_reason": "Diagnostic Reason",
        "trace_step_btn": "Step / Next",
        "trace_play_btn": "Play",
        "trace_stop_btn": "Stop",
        "trace_reset_btn": "Reset",
        "trace_status_empty": "No execution trace loaded.",
        "trace_status_fmt": "Trace: {label}  |  Steps shown: {shown}  |  State: {state}",
        "trace_running": "Playing...",
        "trace_done": "Completed",
        "trace_ready": "Paused / Ready",
        "col_step_idx": "#",
        "col_stage": "Stage",
        "col_desc": "Step Description",
    },
}


def _configure_table_headers(
    table: QTableWidget,
    stretch_cols: tuple[int, ...],
) -> None:
    """Apply generous header padding and resize modes so RTL headers never clip."""
    header = table.horizontalHeader()
    header.setDefaultAlignment(Qt.AlignmentFlag.AlignCenter)
    header.setMinimumHeight(36)
    header.setStretchLastSection(False)
    for col in range(table.columnCount()):
        mode = (
            QHeaderView.ResizeMode.Stretch
            if col in stretch_cols
            else QHeaderView.ResizeMode.ResizeToContents
        )
        header.setSectionResizeMode(col, mode)


def _resolve_eval_files() -> tuple[Path | None, Path | None]:
    """Locate queries.json and qrels.(csv|json) across bundled eval paths."""
    query_candidates = [
        "data/eval/queries.json",
        "data/corpus/eval/queries.json",
    ]
    qrels_candidates = [
        "data/eval/qrels.json",
        "data/eval/qrels.csv",
        "data/corpus/eval/qrels.json",
        "data/corpus/eval/qrels.csv",
    ]
    queries_path: Path | None = None
    for rel in query_candidates:
        cand = get_resource_path(rel)
        if cand.exists():
            queries_path = cand
            break

    qrels_path: Path | None = None
    for rel in qrels_candidates:
        cand = get_resource_path(rel)
        if cand.exists():
            qrels_path = cand
            break

    return queries_path, qrels_path


def _load_eval_dataset(
    queries_path: Path,
    qrels_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, int]]]:
    """Parse queries.json and qrels.(csv|json) using explicit UTF-8 encoding."""
    raw_queries = json.loads(queries_path.read_text(encoding="utf-8"))
    queries: list[dict[str, Any]] = (
        raw_queries if isinstance(raw_queries, list) else raw_queries.get("queries", [])
    )

    qrels: dict[str, dict[str, int]] = {}
    if qrels_path.suffix.lower() == ".json":
        raw_qrels = json.loads(qrels_path.read_text(encoding="utf-8"))
        if isinstance(raw_qrels, dict):
            for qid, doc_map in raw_qrels.items():
                if isinstance(doc_map, dict):
                    qrels[str(qid)] = {str(d): int(r) for d, r in doc_map.items()}
                elif isinstance(doc_map, list):
                    qrels[str(qid)] = {str(d): 1 for d in doc_map}
        elif isinstance(raw_qrels, list):
            for row in raw_qrels:
                qid = str(row["query_id"])
                did = str(row["doc_id"])
                rel = int(row.get("relevance", 1))
                qrels.setdefault(qid, {})[did] = rel
    else:
        with qrels_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                qid = str(row.get("query_id", "")).strip()
                did = str(row.get("doc_id", "")).strip()
                if not qid or not did:
                    continue
                rel = int(float(row.get("relevance", 1)))
                qrels.setdefault(qid, {})[did] = rel

    return queries, qrels


class XRayPanel(QWidget):
    """Live IR X-Ray inspector for term weights, Rocchio updates, charts, and traces."""

    def __init__(
        self,
        index: InvertedIndexProtocol,
        docs: list[ProcedureDoc] | dict[str, ProcedureDoc] | None = None,
        taxonomy: dict[str, DocTaxonomyItem] | None = None,
        *,
        runner: Callable[..., Any] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("XRayPanel")

        self.index = index
        if isinstance(docs, dict):
            self.docs_by_id: dict[str, ProcedureDoc] = dict(docs)
            self.docs: list[ProcedureDoc] = list(docs.values())
        elif isinstance(docs, list):
            self.docs = list(docs)
            self.docs_by_id = {d.doc_id: d for d in self.docs}
        else:
            self.docs = []
            self.docs_by_id = {}

        self.taxonomy: dict[str, DocTaxonomyItem] = dict(taxonomy or {})
        self._runner = runner
        self._lang: str = "ar"

        self._results: list[SearchResult] = []
        self._active_result: SearchResult | None = None
        self._active_model: str = "bm25"
        self._active_query: str = ""
        self._rocchio_delta: dict[str, tuple[float, float]] = {}
        self.last_report: EvaluationReport | None = None
        self.last_failures: list[FailureCase] = []

        # Trace playback state
        self._trace_iterator: Iterator[TraceStep] | None = None
        self._trace_buffer: list[TraceStep] = []
        self._trace_cursor: int = 0
        self._trace_exhausted: bool = True
        self._trace_label: str = ""

        self.play_timer = QTimer(self)
        self.play_timer.setObjectName("trace_play_timer")
        self.play_timer.timeout.connect(self._on_timer_tick)

        pg.setConfigOptions(antialias=True)
        self._build_ui()
        self.plot_top_idf()
        self.retranslate_ui("ar")

    # ------------------------------------------------------------------ #
    # UI Construction
    # ------------------------------------------------------------------ #
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(10)

        # Compact Top Toolbar Card
        toolbar = QFrame(self)
        toolbar.setObjectName("xray_toolbar_card")
        tb_layout = QHBoxLayout(toolbar)
        tb_layout.setContentsMargins(14, 10, 14, 10)
        tb_layout.setSpacing(10)

        self.result_selector_label = QLabel(toolbar)
        self.result_selector_label.setStyleSheet("font-weight: 700; color: #334155;")
        tb_layout.addWidget(self.result_selector_label)

        self.result_selector = QComboBox(toolbar)
        self.result_selector.setObjectName("xray_result_combo")
        self.result_selector.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.result_selector.setMinimumContentsLength(28)
        self.result_selector.currentIndexChanged.connect(self._on_result_selected)
        tb_layout.addWidget(self.result_selector, stretch=1)

        self.run_eval_button = QPushButton(toolbar)
        self.run_eval_button.setObjectName("primary_btn")
        self.run_eval_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.run_eval_button.clicked.connect(self.run_evaluation)
        tb_layout.addWidget(self.run_eval_button)

        root.addWidget(toolbar)

        # Sub-tabs
        self.subtabs = QTabWidget(self)
        self.subtabs.setObjectName("xray_subtabs")

        self._build_term_math_tab()
        self._build_charts_tab()
        self._build_failures_tab()
        self._build_trace_tab()

        root.addWidget(self.subtabs, stretch=1)

    def _build_term_math_tab(self) -> None:
        tab = QWidget(self.subtabs)
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        self.active_summary_label = QLabel(tab)
        self.active_summary_label.setObjectName("xray_active_summary")
        self.active_summary_label.setWordWrap(True)
        self.active_summary_label.setStyleSheet(
            "background-color: #F0FDFA; color: #0B1F3A; border: 1px solid #99F6E4; "
            "border-radius: 8px; padding: 8px 12px; font-size: 13px; font-weight: 700;"
        )
        layout.addWidget(self.active_summary_label)

        self.term_section_label = QLabel(tab)
        self.term_section_label.setStyleSheet(
            "font-size: 14px; font-weight: 700; color: #0B1F3A;"
        )
        layout.addWidget(self.term_section_label)

        self.term_table = QTableWidget(0, 8, tab)
        self.term_table.setObjectName("term_table")
        self.term_table.setAlternatingRowColors(True)
        self.term_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        _configure_table_headers(self.term_table, stretch_cols=(0, 6))
        layout.addWidget(self.term_table, stretch=3)

        self.rocchio_section_label = QLabel(tab)
        self.rocchio_section_label.setStyleSheet(
            "font-size: 14px; font-weight: 700; color: #0B1F3A;"
        )
        layout.addWidget(self.rocchio_section_label)

        self.rocchio_table = QTableWidget(0, 4, tab)
        self.rocchio_table.setObjectName("rocchio_table")
        self.rocchio_table.setAlternatingRowColors(True)
        self.rocchio_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        _configure_table_headers(self.rocchio_table, stretch_cols=(0,))
        layout.addWidget(self.rocchio_table, stretch=2)

        self.subtabs.addTab(tab, "Term Math")

    def _build_charts_tab(self) -> None:
        tab = QWidget(self.subtabs)
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        cairo_font = load_cairo_font(10)

        # Top chart: Top-20 IDF
        self.idf_plot = pg.PlotWidget(tab)
        self.idf_plot.setObjectName("idf_plot")
        self.idf_plot.setBackground("#FFFFFF")
        self.idf_plot.showGrid(x=False, y=True, alpha=0.25)
        self.idf_plot.getAxis("bottom").setStyle(tickFont=cairo_font)
        self.idf_plot.getAxis("left").setStyle(tickFont=cairo_font)
        layout.addWidget(self.idf_plot, stretch=1)

        # Bottom row: Model Comparison + Precision-Recall Curve
        bottom_row = QHBoxLayout()
        bottom_row.setSpacing(10)

        self.model_comparison_plot = pg.PlotWidget(tab)
        self.model_comparison_plot.setObjectName("model_comparison_plot")
        self.model_comparison_plot.setBackground("#FFFFFF")
        self.model_comparison_plot.showGrid(x=False, y=True, alpha=0.25)
        self.model_comparison_plot.getAxis("bottom").setStyle(tickFont=cairo_font)
        self.model_comparison_plot.getAxis("left").setStyle(tickFont=cairo_font)
        bottom_row.addWidget(self.model_comparison_plot, stretch=1)

        self.pr_curve_plot = pg.PlotWidget(tab)
        self.pr_curve_plot.setObjectName("pr_curve_plot")
        self.pr_curve_plot.setBackground("#FFFFFF")
        self.pr_curve_plot.showGrid(x=True, y=True, alpha=0.25)
        self.pr_curve_plot.getAxis("bottom").setStyle(tickFont=cairo_font)
        self.pr_curve_plot.getAxis("left").setStyle(tickFont=cairo_font)
        bottom_row.addWidget(self.pr_curve_plot, stretch=1)

        layout.addLayout(bottom_row, stretch=1)
        self.subtabs.addTab(tab, "Charts")

    def _build_failures_tab(self) -> None:
        tab = QWidget(self.subtabs)
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        self.failure_table = QTableWidget(0, 7, tab)
        self.failure_table.setObjectName("failure_table")
        self.failure_table.setAlternatingRowColors(True)
        self.failure_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        _configure_table_headers(self.failure_table, stretch_cols=(2, 6))
        layout.addWidget(self.failure_table, stretch=1)

        self.subtabs.addTab(tab, "Failures")

    def _build_trace_tab(self) -> None:
        tab = QWidget(self.subtabs)
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        controls = QHBoxLayout()
        controls.setSpacing(8)

        self.step_next_button = QPushButton(tab)
        self.step_next_button.setObjectName("primary_btn")
        self.step_next_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.step_next_button.clicked.connect(self.step_next)
        controls.addWidget(self.step_next_button)

        self.play_button = QPushButton(tab)
        self.play_button.setObjectName("secondary_btn")
        self.play_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.play_button.clicked.connect(self.start_play)
        controls.addWidget(self.play_button)

        self.stop_button = QPushButton(tab)
        self.stop_button.setObjectName("secondary_btn")
        self.stop_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.stop_button.clicked.connect(self.stop_play)
        controls.addWidget(self.stop_button)

        self.reset_trace_button = QPushButton(tab)
        self.reset_trace_button.setObjectName("secondary_btn")
        self.reset_trace_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.reset_trace_button.clicked.connect(self.reset_trace)
        controls.addWidget(self.reset_trace_button)

        self.trace_status_label = QLabel(tab)
        self.trace_status_label.setStyleSheet(
            "font-size: 12px; font-weight: 700; color: #475569; padding: 0 8px;"
        )
        controls.addWidget(self.trace_status_label, stretch=1)

        layout.addLayout(controls)

        body_row = QHBoxLayout()
        body_row.setSpacing(10)

        self.trace_table = QTableWidget(0, 3, tab)
        self.trace_table.setObjectName("trace_table")
        self.trace_table.setAlternatingRowColors(True)
        self.trace_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.trace_table.currentCellChanged.connect(self._on_trace_row_changed)
        _configure_table_headers(self.trace_table, stretch_cols=(2,))
        body_row.addWidget(self.trace_table, stretch=3)

        self.trace_payload_view = QPlainTextEdit(tab)
        self.trace_payload_view.setObjectName("trace_payload_view")
        self.trace_payload_view.setReadOnly(True)
        self.trace_payload_view.setStyleSheet(
            "background-color: #0F172A; color: #E2E8F0; border-radius: 8px; "
            "padding: 10px; font-family: Consolas, 'Cairo', monospace; font-size: 12px;"
        )
        body_row.addWidget(self.trace_payload_view, stretch=2)

        layout.addLayout(body_row, stretch=1)
        self.subtabs.addTab(tab, "Trace Player")

    # ------------------------------------------------------------------ #
    # Bilingual Retranslation
    # ------------------------------------------------------------------ #
    def retranslate_ui(self, lang: str) -> None:
        """Update all headers, sub-tabs, chart titles, and buttons cleanly in ``lang``."""
        self._lang = "en" if str(lang).lower().startswith("en") else "ar"
        strings = _XRAY_STRINGS[self._lang]

        self.result_selector_label.setText(strings["result_label"])
        self.run_eval_button.setText(strings["run_eval_btn"])

        self.subtabs.setTabText(0, strings["tab_term_math"])
        self.subtabs.setTabText(1, strings["tab_charts"])
        self.subtabs.setTabText(2, strings["tab_failures"])
        self.subtabs.setTabText(3, strings["tab_trace"])

        self.term_section_label.setText(strings["term_section"])
        self.rocchio_section_label.setText(strings["rocchio_section"])

        self.term_table.setHorizontalHeaderLabels(
            [
                strings["col_term"],
                strings["col_type"],
                strings["col_weight"],
                strings["col_tf"],
                strings["col_df"],
                strings["col_idf"],
                strings["col_fields"],
                strings["col_score"],
            ]
        )
        self.rocchio_table.setHorizontalHeaderLabels(
            [
                strings["col_term"],
                strings["col_old_w"],
                strings["col_new_w"],
                strings["col_delta"],
            ]
        )
        self.failure_table.setHorizontalHeaderLabels(
            [
                strings["fail_qid"],
                strings["fail_model"],
                strings["fail_query"],
                strings["fail_pk"],
                strings["fail_recall"],
                strings["fail_missed"],
                strings["fail_reason"],
            ]
        )
        self.trace_table.setHorizontalHeaderLabels(
            [
                strings["col_step_idx"],
                strings["col_stage"],
                strings["col_desc"],
            ]
        )

        self.step_next_button.setText(strings["trace_step_btn"])
        self.play_button.setText(strings["trace_play_btn"])
        self.stop_button.setText(strings["trace_stop_btn"])
        self.reset_trace_button.setText(strings["trace_reset_btn"])

        self.idf_plot.setTitle(strings["idf_chart_title"], color="#0B1F3A", size="12pt")
        self.model_comparison_plot.setTitle(
            strings["model_chart_title"], color="#0B1F3A", size="11pt"
        )
        self.pr_curve_plot.setTitle(strings["pr_chart_title"], color="#0B1F3A", size="11pt")

        self._refresh_result_selector()
        self._render_active_result()
        self._render_rocchio_table()
        if self.last_failures:
            self._render_failures(self.last_failures)
        self._update_trace_status()

    # ------------------------------------------------------------------ #
    # Search Result & Rocchio Synchronization
    # ------------------------------------------------------------------ #
    def set_search_result(
        self,
        result: SearchResult | None,
        *,
        model: str = "bm25",
        query: str = "",
    ) -> None:
        """Inspect a single ``SearchResult`` in Term Math."""
        self.set_search_results([result] if result is not None else [], model=model, query=query)

    def set_search_results(
        self,
        results: list[SearchResult],
        *,
        model: str = "bm25",
        query: str = "",
    ) -> None:
        """Populate the result selector combo and inspect the top ``SearchResult``."""
        self._results = list(results)
        self._active_model = model or "bm25"
        self._active_query = query
        self._active_result = self._results[0] if self._results else None
        self._refresh_result_selector()
        self._render_active_result()

    def _refresh_result_selector(self) -> None:
        self.result_selector.blockSignals(True)
        self.result_selector.clear()
        if not self._results:
            self.result_selector.addItem(_XRAY_STRINGS[self._lang]["no_results_item"])
        else:
            for rank, res in enumerate(self._results, start=1):
                title = (
                    res.doc.title_ar
                    if self._lang == "ar"
                    else res.doc.title_en
                )
                score = res.final_score if res.final_score > 0 else res.ir_score
                self.result_selector.addItem(
                    f"#{rank} — {title} ({score:.3f})", userData=rank - 1
                )
        self.result_selector.blockSignals(False)

    def _on_result_selected(self, idx: int) -> None:
        if 0 <= idx < len(self._results):
            self._active_result = self._results[idx]
            self._render_active_result()

    def _render_active_result(self) -> None:
        strings = _XRAY_STRINGS[self._lang]
        res = self._active_result
        self.term_table.setRowCount(0)

        if res is None:
            self.active_summary_label.setText(strings["active_summary_empty"])
            return

        self.active_summary_label.setText(
            strings["active_summary_fmt"].format(
                model=self._active_model.upper(),
                query=self._active_query or "—",
                ir=res.ir_score,
                ready=res.readiness_score,
                final=res.final_score,
            )
        )

        self.term_table.setRowCount(len(res.term_details))
        for row_idx, detail in enumerate(res.term_details):
            origin = (
                strings["type_synonym"]
                if detail.is_synonym
                else strings["type_original"]
            )
            fields_str = ", ".join(
                f"{fname}: {val:.2f}"
                for fname, val in sorted(detail.field_contributions.items())
            ) or "—"

            cells = [
                detail.term,
                origin,
                f"{detail.expansion_weight:.2f}",
                str(detail.tf),
                str(detail.df),
                f"{detail.idf:.4f}",
                fields_str,
                f"{detail.term_score:.4f}",
            ]
            for col_idx, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if col_idx not in (0, 6):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.term_table.setItem(row_idx, col_idx, item)

    def set_rocchio_delta(self, delta_map: dict[str, tuple[float, float]]) -> None:
        """Display Rocchio before-vs-after query weights ``{term: (old, new)}``."""
        self._rocchio_delta = dict(delta_map)
        self._render_rocchio_table()

    def _render_rocchio_table(self) -> None:
        self.rocchio_table.setRowCount(0)
        if not self._rocchio_delta:
            return
        ordered = sorted(
            self._rocchio_delta.items(),
            key=lambda kv: (-abs(kv[1][1] - kv[1][0]), kv[0]),
        )
        self.rocchio_table.setRowCount(len(ordered))
        for row_idx, (term, (old_w, new_w)) in enumerate(ordered):
            delta = new_w - old_w
            values = [term, f"{old_w:.4f}", f"{new_w:.4f}", f"{delta:+.4f}"]
            for col_idx, text in enumerate(values):
                item = QTableWidgetItem(text)
                if col_idx > 0:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.rocchio_table.setItem(row_idx, col_idx, item)

    # ------------------------------------------------------------------ #
    # pyqtgraph Visualizations (Top-20 Non-Numeric IDF, Model Bars, P-R)
    # ------------------------------------------------------------------ #
    def plot_top_idf(self, top_n: int = 20) -> list[tuple[str, float]]:
        """Plot top ``top_n`` non-numeric domain terms by IDF."""
        self.idf_plot.clear()
        idf_table = getattr(self.index.stats, "idf_table", {}) or {}
        if not idf_table:
            idf_table = {
                term: self.index.idf(term) for term in self.index.vocabulary()
            }

        filtered = [
            (term, float(val))
            for term, val in idf_table.items()
            if term and not term.isdigit()
        ]
        filtered.sort(key=lambda kv: (-kv[1], kv[0]))
        top_items = filtered[:top_n]

        if not top_items:
            return []

        xs = list(range(len(top_items)))
        ys = [val for _, val in top_items]
        ticks = [[(i, term) for i, (term, _) in enumerate(top_items)]]

        bar_item = pg.BarGraphItem(
            x=xs,
            height=ys,
            width=0.62,
            brush=pg.mkBrush("#0F766E"),
            pen=pg.mkPen("#0B1F3A", width=1),
        )
        self.idf_plot.addItem(bar_item)
        bottom_axis = self.idf_plot.getAxis("bottom")
        bottom_axis.setTicks(ticks)
        self.idf_plot.setTitle(
            _XRAY_STRINGS[self._lang]["idf_chart_title"], color="#0B1F3A", size="12pt"
        )
        return top_items

    def plot_model_comparison(self, report: EvaluationReport) -> None:
        """Render grouped bar chart comparing retrieval models across metrics."""
        self.model_comparison_plot.clear()
        if not report.summary:
            return

        metrics = ["P@K", "Recall", "F1", "MAP", "NDCG@K"]
        models = list(report.summary.keys())
        palette = {
            "boolean": "#64748B",
            "tfidf": "#0B1F3A",
            "bm25": "#0D9488",
        }
        num_models = max(1, len(models))
        bar_width = 0.72 / num_models

        for m_idx, model in enumerate(models):
            m_scores = report.summary.get(model, {})
            xs = [
                i - 0.36 + bar_width * (m_idx + 0.5)
                for i in range(len(metrics))
            ]
            ys = [float(m_scores.get(metric, 0.0)) for metric in metrics]
            color = palette.get(model.lower(), "#0F766E")
            bars = pg.BarGraphItem(
                x=xs,
                height=ys,
                width=bar_width * 0.9,
                brush=pg.mkBrush(color),
                name=model.upper(),
            )
            self.model_comparison_plot.addItem(bars)

        ticks = [[(i, m) for i, m in enumerate(metrics)]]
        self.model_comparison_plot.getAxis("bottom").setTicks(ticks)
        self.model_comparison_plot.setYRange(0.0, 1.05)

    def plot_pr_curve(self, report: EvaluationReport) -> None:
        """Render Precision-Recall curves for all evaluated models."""
        self.pr_curve_plot.clear()
        if not report.pr_curves:
            return

        self.pr_curve_plot.addLegend(offset=(10, 10))
        colors = {
            "boolean": "#64748B",
            "tfidf": "#0B1F3A",
            "bm25": "#0D9488",
        }
        for model, points in report.pr_curves.items():
            if not points:
                continue
            xs = [float(pt[0]) for pt in points]
            ys = [float(pt[1]) for pt in points]
            pen = pg.mkPen(color=colors.get(model.lower(), "#0F766E"), width=2.5)
            self.pr_curve_plot.plot(
                xs,
                ys,
                pen=pen,
                symbol="o",
                symbolSize=6,
                name=model.upper(),
            )
        self.pr_curve_plot.setXRange(0.0, 1.02)
        self.pr_curve_plot.setYRange(0.0, 1.05)

    # ------------------------------------------------------------------ #
    # Benchmark Evaluation & Failure Analysis
    # ------------------------------------------------------------------ #
    def set_evaluation_report(
        self,
        report: EvaluationReport,
        failures: list[FailureCase] | None = None,
    ) -> None:
        """Populate benchmark charts and failure analysis table from ``report``."""
        self.last_report = report
        self.plot_model_comparison(report)
        self.plot_pr_curve(report)
        if failures is None:
            failures = self._compute_failures(report)
        self.last_failures = list(failures)
        self._render_failures(self.last_failures)

    def _compute_failures(self, report: EvaluationReport) -> list[FailureCase]:
        sig = inspect.signature(analyze_failures)
        kwargs: dict[str, Any] = {}
        for pname in sig.parameters:
            if pname == "report":
                kwargs[pname] = report
            elif pname == "index":
                kwargs[pname] = self.index
            elif pname == "docs_by_id":
                kwargs[pname] = self.docs_by_id
        return list(analyze_failures(**kwargs))

    def _render_failures(self, failures: list[FailureCase]) -> None:
        self.failure_table.setRowCount(len(failures))
        for row_idx, fc in enumerate(failures):
            missed = ", ".join(fc.missed_doc_ids) if fc.missed_doc_ids else "—"
            vals = [
                fc.query_id,
                fc.model.upper(),
                fc.query_text,
                f"{fc.precision_at_k:.3f}",
                f"{fc.recall:.3f}",
                missed,
                fc.reason,
            ]
            for col_idx, text in enumerate(vals):
                item = QTableWidgetItem(text)
                if col_idx in (0, 1, 3, 4):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.failure_table.setItem(row_idx, col_idx, item)

    def run_evaluation(self) -> EvaluationReport | None:
        """Execute benchmark evaluation using bundled queries & qrels via ``get_resource_path``."""
        queries_path, qrels_path = _resolve_eval_files()
        if queries_path is None or qrels_path is None:
            return None

        queries, qrels = _load_eval_dataset(queries_path, qrels_path)
        if not queries or not qrels:
            return None

        def _work() -> tuple[EvaluationReport, list[FailureCase]]:
            sig = inspect.signature(evaluate_models)
            kwargs: dict[str, Any] = {}
            for pname in sig.parameters:
                if pname == "queries":
                    kwargs[pname] = queries
                elif pname == "qrels":
                    kwargs[pname] = qrels
                elif pname == "index":
                    kwargs[pname] = self.index
                elif pname == "docs_by_id":
                    kwargs[pname] = self.docs_by_id
                elif pname == "k":
                    kwargs[pname] = 5
            report = evaluate_models(**kwargs)
            failures = self._compute_failures(report)
            return report, failures

        def _done(payload: tuple[EvaluationReport, list[FailureCase]]) -> None:
            report, failures = payload
            self.set_evaluation_report(report, failures)
            self.subtabs.setCurrentIndex(1)

        if callable(self._runner):
            self._runner(_work, on_result=_done)
            return None

        report, failures = _work()
        _done((report, failures))
        return report

    # ------------------------------------------------------------------ #
    # Trace Step-by-Step Playback
    # ------------------------------------------------------------------ #
    def load_trace(
        self,
        trace_iter: Iterable[TraceStep],
        *,
        label: str = "",
    ) -> None:
        """Attach a ``trace_*`` generator/iterable and show its initial step."""
        self.stop_play()
        self._trace_iterator = iter(trace_iter)
        self._trace_buffer = []
        self._trace_cursor = 0
        self._trace_exhausted = False
        self._trace_label = label or "Pipeline Trace"
        self.trace_table.setRowCount(0)
        self.trace_payload_view.clear()
        self.step_next()

    def step_next(self) -> TraceStep | None:
        """Advance one ``TraceStep`` forward; stops cleanly at generator exhaustion."""
        if self._trace_cursor < len(self._trace_buffer):
            step = self._trace_buffer[self._trace_cursor]
            self._trace_cursor += 1
            self._append_trace_row(step)
            self._update_trace_status()
            return step

        if self._trace_iterator is None or self._trace_exhausted:
            self._trace_exhausted = True
            self.stop_play()
            self._update_trace_status()
            return None

        try:
            step = next(self._trace_iterator)
        except StopIteration:
            self._trace_exhausted = True
            self.stop_play()
            self._update_trace_status()
            return None

        self._trace_buffer.append(step)
        self._trace_cursor = len(self._trace_buffer)
        self._append_trace_row(step)
        self._update_trace_status()
        return step

    def start_play(self, interval_ms: int = 600) -> None:
        """Start automatic step-by-step timer playback."""
        if self._trace_exhausted and self._trace_cursor >= len(self._trace_buffer):
            return
        self.play_timer.start(max(50, int(interval_ms)))
        self._update_trace_status()

    def stop_play(self) -> None:
        """Pause automatic timer playback."""
        if self.play_timer.isActive():
            self.play_timer.stop()
        self._update_trace_status()

    def reset_trace(self) -> None:
        """Rewind already-captured trace steps back to step 0."""
        self.stop_play()
        self._trace_cursor = 0
        self.trace_table.setRowCount(0)
        self.trace_payload_view.clear()
        if self._trace_buffer:
            self.step_next()
        else:
            self._update_trace_status()

    def _on_timer_tick(self) -> None:
        step = self.step_next()
        if step is None:
            self.stop_play()

    def _append_trace_row(self, step: TraceStep) -> None:
        row_idx = self.trace_table.rowCount()
        self.trace_table.insertRow(row_idx)
        idx_item = QTableWidgetItem(str(step.step_index))
        idx_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        self.trace_table.setItem(row_idx, 0, idx_item)
        self.trace_table.setItem(row_idx, 1, QTableWidgetItem(step.stage))
        self.trace_table.setItem(row_idx, 2, QTableWidgetItem(step.description))
        self.trace_table.selectRow(row_idx)
        self._show_step_payload(step)

    def _on_trace_row_changed(
        self,
        current_row: int,
        _current_col: int,
        _prev_row: int,
        _prev_col: int,
    ) -> None:
        if 0 <= current_row < len(self._trace_buffer):
            self._show_step_payload(self._trace_buffer[current_row])

    def _show_step_payload(self, step: TraceStep) -> None:
        formatted = json.dumps(step.payload, ensure_ascii=False, indent=2, default=str)
        self.trace_payload_view.setPlainText(formatted)

    def _update_trace_status(self) -> None:
        strings = _XRAY_STRINGS[self._lang]
        if not self._trace_label and not self._trace_buffer:
            self.trace_status_label.setText(strings["trace_status_empty"])
            return
        if self.play_timer.isActive():
            state = strings["trace_running"]
        elif self._trace_exhausted and self._trace_cursor >= len(self._trace_buffer):
            state = strings["trace_done"]
        else:
            state = strings["trace_ready"]

        self.trace_status_label.setText(
            strings["trace_status_fmt"].format(
                label=self._trace_label,
                shown=self._trace_cursor,
                state=state,
            )
        )