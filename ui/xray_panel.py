"""IR X-Ray Inspector, pyqtgraph analytics charts & trace playback (Issue #17).

Provides:
* Per-term scoring inspector table (``term, TF, DF, IDF, field boosts,
  term_score``) populated directly from ``SearchResult.term_details``, plus
  Cosine norm / BM25 parameter header and Rocchio old-vs-new delta table.
* Three Cairo-styled ``pyqtgraph`` charts (Top-20 IDF bar chart, Model
  Comparison grouped bar chart, and 11-point Precision-Recall curves).
* Failure Analysis table populated from ``retrieval.evaluator.analyze_failures``
  (``FailureCase``) with optional asynchronous benchmark runner.
* Interactive **Step / Next / Play / Pause / Reset** playback controller for
  any ``trace_*`` generator yielding ``TraceStep`` snapshots.

Architectural boundary: presentation & visualization only — zero IR math,
normalization, stemming, scoring, or filtering logic.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

import pyqtgraph as pg
from PySide6.QtCore import Qt, QThreadPool, QTimer, Signal, Slot
from PySide6.QtGui import QCloseEvent, QFont
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from core.models import (
    EvaluationReport,
    FailureCase,
    InvertedIndexProtocol,
    ProcedureDoc,
    SearchResult,
    TraceStep,
)
from retrieval.evaluator import analyze_failures, evaluate_models
from ui.main_window import AsyncTaskRunnable, load_cairo_font

# Configure pyqtgraph for clean offscreen & desktop rendering (no OpenGL needed)
pg.setConfigOptions(
    useOpenGL=False,
    antialias=True,
    background="#FFFFFF",
    foreground="#102A43",
)

__all__ = ["XRayPanel"]

_MODEL_COLORS: dict[str, str] = {
    "boolean": "#64748B",
    "tfidf": "#0284C7",
    "bm25": "#0D9488",
}
_MODEL_LABELS: dict[str, str] = {
    "boolean": "Boolean",
    "tfidf": "TF-IDF Cosine",
    "bm25": "BM25",
}
_SUMMARY_METRICS: tuple[str, ...] = ("P@K", "Recall", "F1", "MAP", "NDCG@K")


def _style_plot_with_cairo(
    plot: pg.PlotWidget,
    title: str,
    *,
    x_label: str,
    y_label: str,
    cairo_font: QFont,
) -> None:
    """Apply Cairo font and readable colors to a ``pyqtgraph.PlotWidget``."""
    plot.setFont(cairo_font)
    plot.setBackground("#FFFFFF")
    plot.showGrid(x=True, y=True, alpha=0.25)

    family = cairo_font.family()
    plot.setTitle(
        f'<span style="font-family:\'{family}\'; font-size:11pt; '
        f'font-weight:bold; color:#102A43;">{title}</span>'
    )
    axis_style = {
        "color": "#334E68",
        "font-size": "9pt",
        "font-family": family,
    }
    plot.setLabel("bottom", x_label, **axis_style)
    plot.setLabel("left", y_label, **axis_style)

    tick_font = QFont(cairo_font)
    tick_font.setPointSize(8)
    for side in ("bottom", "left"):
        axis = plot.getAxis(side)
        if axis is not None:
            axis.setStyle(tickFont=tick_font)
            axis.setTextPen(pg.mkPen("#334E68"))
            label_item = getattr(axis, "label", None)
            if label_item is not None and hasattr(label_item, "setFont"):
                label_item.setFont(tick_font)

    title_label = getattr(plot.getPlotItem(), "titleLabel", None)
    if title_label is not None and hasattr(title_label, "item"):
        title_font = QFont(cairo_font)
        title_font.setPointSize(10)
        title_font.setBold(True)
        title_label.item.setFont(title_font)


class XRayPanel(QWidget):
    """IR X-Ray Inspector with scoring tables, pyqtgraph charts, and trace playback."""

    trace_step_advanced = Signal(object)   # TraceStep
    trace_exhausted = Signal()
    evaluation_completed = Signal(object)  # EvaluationReport

    def __init__(
        self,
        index: InvertedIndexProtocol | None = None,
        docs_by_id: Mapping[str, ProcedureDoc] | None = None,
        *,
        thread_pool: QThreadPool | None = None,
        play_interval_ms: int = 450,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("xrayPanel")
        self.cairo_font: QFont = load_cairo_font(10)
        self.setFont(self.cairo_font)

        self._index: InvertedIndexProtocol | None = index
        self._docs_by_id: dict[str, ProcedureDoc] = dict(docs_by_id) if docs_by_id else {}
        self._thread_pool = thread_pool or QThreadPool.globalInstance()
        self._active_runnables: set[AsyncTaskRunnable] = set()
        self._active_tasks = 0

        self._current_result: SearchResult | None = None
        self._current_report: EvaluationReport | None = None
        self._current_failures: list[FailureCase] = []
        self._rocchio_delta: dict[str, tuple[float, float]] = {}

        # Trace playback state
        self._trace_iterator: Iterator[TraceStep] | None = None
        self._trace_history: list[TraceStep] = []
        self._trace_exhausted: bool = True
        self._play_timer = QTimer(self)
        self._play_timer.setInterval(max(10, int(play_interval_ms)))
        self._play_timer.timeout.connect(self._on_play_tick)

        self._build_ui()
        if self._index is not None:
            self.plot_top_idf(self._index)

    # ------------------------------------------------------------------ #
    # UI Construction                                                    #
    # ------------------------------------------------------------------ #
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(8)

        header = QLabel(
            "مختبر تحليل الاسترجاع  |  IR X-Ray Inspector & Analytics",
            self,
        )
        header.setObjectName("xrayHeaderLabel")
        h_font = QFont(self.cairo_font)
        h_font.setPointSize(12)
        h_font.setBold(True)
        header.setFont(h_font)
        root.addWidget(header)

        self.sub_tabs = QTabWidget(self)
        self.sub_tabs.setObjectName("xraySubTabs")
        self.sub_tabs.addTab(self._build_term_inspector_tab(), "تفاصيل الأوزان / Term Math")
        self.sub_tabs.addTab(self._build_charts_tab(), "الرسوم البيانية / Charts")
        self.sub_tabs.addTab(self._build_failures_tab(), "تحليل الأخطاء / Failures")
        self.sub_tabs.addTab(self._build_trace_tab(), "تتبع الخطوات / Trace Player")
        root.addWidget(self.sub_tabs, 1)

    def _build_term_inspector_tab(self) -> QWidget:
        tab = QWidget(self)
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        # Procedure + Model params summary banner
        banner = QFrame(tab)
        banner.setObjectName("xrayResultSummaryFrame")
        banner.setStyleSheet(
            "QFrame#xrayResultSummaryFrame { background-color: #F1F5F9; "
            "border: 1px solid #CBD5E1; border-radius: 6px; }"
        )
        b_layout = QVBoxLayout(banner)
        b_layout.setContentsMargins(10, 8, 10, 8)
        b_layout.setSpacing(4)

        self.result_title_label = QLabel(
            "اختر نتيجة بحث لعرض جدول الأوزان  |  Select a search result to inspect term math",
            banner,
        )
        self.result_title_label.setObjectName("xrayResultTitleLabel")
        t_font = QFont(self.cairo_font)
        t_font.setBold(True)
        self.result_title_label.setFont(t_font)
        self.result_title_label.setWordWrap(True)

        self.model_params_label = QLabel(
            "النموذج / Model: —  |  Cosine Norms / BM25 Params: —",
            banner,
        )
        self.model_params_label.setObjectName("xrayModelParamsLabel")
        self.model_params_label.setWordWrap(True)

        b_layout.addWidget(self.result_title_label)
        b_layout.addWidget(self.model_params_label)
        layout.addWidget(banner)

        splitter = QSplitter(Qt.Orientation.Vertical, tab)

        # Term Details Table
        term_box = QWidget(splitter)
        term_layout = QVBoxLayout(term_box)
        term_layout.setContentsMargins(0, 0, 0, 0)
        term_layout.setSpacing(4)

        term_lbl = QLabel("جدول مساهمة الكلمات / Per-Term Score Breakdown", term_box)
        term_lbl.setFont(t_font)
        term_layout.addWidget(term_lbl)

        self.term_table = QTableWidget(0, 7, term_box)
        self.term_table.setObjectName("xrayTermTable")
        self.term_table.setFont(self.cairo_font)
        self.term_table.setHorizontalHeaderLabels(
            [
                "الكلمة / Term",
                "النوع والوزن / Type & Weight",
                "TF",
                "DF",
                "IDF",
                "أوزان الحقول / Field Boosts",
                "الدرجة / Term Score",
            ]
        )
        self.term_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        self.term_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.term_table.setAlternatingRowColors(True)
        term_layout.addWidget(self.term_table, 1)
        splitter.addWidget(term_box)

        # Rocchio Old vs New Weights Table
        rocchio_box = QWidget(splitter)
        rocchio_layout = QVBoxLayout(rocchio_box)
        rocchio_layout.setContentsMargins(0, 4, 0, 0)
        rocchio_layout.setSpacing(4)

        rocchio_lbl = QLabel(
            "تغييرات أوزان Rocchio (قبل وبعد)  |  Rocchio Query Vector Delta (Old vs. New)",
            rocchio_box,
        )
        rocchio_lbl.setFont(t_font)
        rocchio_layout.addWidget(rocchio_lbl)

        self.rocchio_table = QTableWidget(0, 4, rocchio_box)
        self.rocchio_table.setObjectName("xrayRocchioTable")
        self.rocchio_table.setFont(self.cairo_font)
        self.rocchio_table.setHorizontalHeaderLabels(
            [
                "الكلمة / Term",
                "الوزن السابق / Old Weight",
                "الوزن الجديد / New Weight",
                "التغير / Delta (Δ)",
            ]
        )
        self.rocchio_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        self.rocchio_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.rocchio_table.setAlternatingRowColors(True)
        rocchio_layout.addWidget(self.rocchio_table, 1)
        splitter.addWidget(rocchio_box)

        splitter.setSizes([320, 180])
        layout.addWidget(splitter, 1)
        return tab

    def _build_charts_tab(self) -> QWidget:
        tab = QWidget(self)
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        self.charts_tabs = QTabWidget(tab)
        self.charts_tabs.setObjectName("xrayChartsSubTabs")

        # Chart 1: Top-20 IDF Terms
        self.idf_plot = pg.PlotWidget(tab)
        self.idf_plot.setObjectName("xrayTopIdfPlot")
        _style_plot_with_cairo(
            self.idf_plot,
            "أعلى 20 كلمة حسب قيمة IDF  |  Top-20 Discriminative Terms (IDF)",
            x_label="الكلمات / Terms",
            y_label="IDF (log10)",
            cairo_font=self.cairo_font,
        )
        self.charts_tabs.addTab(self.idf_plot, "أعلى 20 IDF / Top-20 IDF")

        # Chart 2: Model Comparison (P@K, Recall, F1, MAP, NDCG@K)
        self.model_comp_plot = pg.PlotWidget(tab)
        self.model_comp_plot.setObjectName("xrayModelComparisonPlot")
        _style_plot_with_cairo(
            self.model_comp_plot,
            "مقارنة نماذج الاسترجاع  |  Retrieval Model Comparison",
            x_label="المقياس / Metric",
            y_label="القيمة / Score (0.0 – 1.0)",
            cairo_font=self.cairo_font,
        )
        self.model_comp_legend = self.model_comp_plot.addLegend()
        self.charts_tabs.addTab(self.model_comp_plot, "مقارنة النماذج / Models")

        # Chart 3: Precision-Recall Curves
        self.pr_curve_plot = pg.PlotWidget(tab)
        self.pr_curve_plot.setObjectName("xrayPrCurvePlot")
        _style_plot_with_cairo(
            self.pr_curve_plot,
            "منحنى الدقة والاستدعاء  |  11-Point Precision-Recall Curves",
            x_label="الاستدعاء / Recall",
            y_label="الدقة / Precision",
            cairo_font=self.cairo_font,
        )
        self.pr_curve_legend = self.pr_curve_plot.addLegend()
        self.charts_tabs.addTab(self.pr_curve_plot, "منحنى P-R / P-R Curve")

        layout.addWidget(self.charts_tabs, 1)
        return tab

    def _build_failures_tab(self) -> QWidget:
        tab = QWidget(self)
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        top_row = QHBoxLayout()
        self.failure_summary_label = QLabel(
            "حالات الفشل المرصودة: 0  |  Flagged Failure Cases: 0",
            tab,
        )
        self.failure_summary_label.setObjectName("xrayFailureSummaryLabel")
        bold_font = QFont(self.cairo_font)
        bold_font.setBold(True)
        self.failure_summary_label.setFont(bold_font)
        top_row.addWidget(self.failure_summary_label, 1)
        layout.addLayout(top_row)

        self.failure_table = QTableWidget(0, 7, tab)
        self.failure_table.setObjectName("xrayFailureTable")
        self.failure_table.setFont(self.cairo_font)
        self.failure_table.setHorizontalHeaderLabels(
            [
                "المعرف / Query ID",
                "النموذج / Model",
                "نص الاستعلام / Query Text",
                "P@K",
                "Recall",
                "المفقود / Missed Docs",
                "التشخيص / Reason",
            ]
        )
        self.failure_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        self.failure_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.failure_table.setAlternatingRowColors(True)
        layout.addWidget(self.failure_table, 1)
        return tab

    def _build_trace_tab(self) -> QWidget:
        tab = QWidget(self)
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        controls = QHBoxLayout()
        controls.setSpacing(8)

        self.step_button = QPushButton("خطوة / Step", tab)
        self.step_button.setObjectName("xrayTraceStepButton")
        self.step_button.setEnabled(False)
        self.step_button.clicked.connect(self.step_next)

        self.next_button = QPushButton("التالي / Next ▶", tab)
        self.next_button.setObjectName("xrayTraceNextButton")
        self.next_button.setEnabled(False)
        self.next_button.clicked.connect(self.step_next)

        self.play_button = QPushButton("تشغيل / Play ⏩", tab)
        self.play_button.setObjectName("xrayTracePlayButton")
        self.play_button.setEnabled(False)
        self.play_button.clicked.connect(self.toggle_play)

        self.reset_trace_button = QPushButton("مسح / Clear", tab)
        self.reset_trace_button.setObjectName("xrayTraceResetButton")
        self.reset_trace_button.setEnabled(False)
        self.reset_trace_button.clicked.connect(self.clear_trace)

        self.trace_status_label = QLabel(
            "لا يوجد مسار نشط  |  No active trace loaded",
            tab,
        )
        self.trace_status_label.setObjectName("xrayTraceStatusLabel")

        controls.addWidget(self.step_button)
        controls.addWidget(self.next_button)
        controls.addWidget(self.play_button)
        controls.addWidget(self.reset_trace_button)
        controls.addWidget(self.trace_status_label, 1)
        layout.addLayout(controls)

        splitter = QSplitter(Qt.Orientation.Horizontal, tab)

        self.trace_list = QListWidget(splitter)
        self.trace_list.setObjectName("xrayTraceHistoryList")
        self.trace_list.setFont(self.cairo_font)
        self.trace_list.setAlternatingRowColors(True)
        self.trace_list.currentRowChanged.connect(self._on_trace_row_selected)

        self.trace_payload_view = QPlainTextEdit(splitter)
        self.trace_payload_view.setObjectName("xrayTracePayloadView")
        self.trace_payload_view.setFont(self.cairo_font)
        self.trace_payload_view.setReadOnly(True)
        self.trace_payload_view.setPlaceholderText(
            "ستظهر تفاصيل كل خطوة (TraceStep payload) هنا..."
        )

        splitter.addWidget(self.trace_list)
        splitter.addWidget(self.trace_payload_view)
        splitter.setSizes([340, 520])
        layout.addWidget(splitter, 1)
        return tab

    # ------------------------------------------------------------------ #
    # Context & Term / Rocchio Inspection                                #
    # ------------------------------------------------------------------ #
    def set_context(
        self,
        index: InvertedIndexProtocol,
        docs_by_id: Mapping[str, ProcedureDoc],
    ) -> None:
        """Bind index and corpus, rendering the Top-20 IDF chart immediately."""
        self._index = index
        self._docs_by_id = dict(docs_by_id)
        self.plot_top_idf(index)

    def set_search_result(
        self,
        result: SearchResult,
        *,
        model: str = "bm25",
        query_norm: float | None = None,
        doc_norm: float | None = None,
        bm25_k1: float = 1.2,
        bm25_b: float = 0.75,
    ) -> None:
        """Populate the term breakdown table and model parameter header from ``result``."""
        self._current_result = result
        doc = result.doc
        self.result_title_label.setText(
            f"{doc.title_ar}  —  {doc.title_en}  [{doc.doc_id}]"
        )

        # Read precomputed doc_norm / doc_length from index if available (no IR math here)
        resolved_dnorm = doc_norm
        resolved_dl = None
        resolved_avgdl = None
        if self._index is not None:
            if resolved_dnorm is None:
                resolved_dnorm = self._index.doc_norm(doc.doc_id)
            resolved_dl = self._index.doc_length(doc.doc_id)
            resolved_avgdl = self._index.stats.avg_doc_length

        norm_parts: list[str] = [
            f"النموذج / Model: {model.upper()}",
            f"IR: {result.ir_score:.6f}",
            f"Readiness: {result.readiness_score:.2f}",
            f"Final: {result.final_score:.6f}",
        ]
        if model.lower() == "tfidf":
            if query_norm is not None:
                norm_parts.append(f"||q||: {query_norm:.6f}")
            if resolved_dnorm is not None:
                norm_parts.append(f"||d||: {resolved_dnorm:.6f}")
        elif model.lower() == "bm25":
            norm_parts.append(f"k1={bm25_k1}, b={bm25_b}")
            if resolved_dl is not None and resolved_avgdl is not None:
                norm_parts.append(f"dl_w={resolved_dl:.2f}, avgdl_w={resolved_avgdl:.2f}")
        self.model_params_label.setText("  |  ".join(norm_parts))

        details = list(result.term_details)
        self.term_table.setRowCount(len(details))
        for row_idx, detail in enumerate(details):
            kind_label = (
                f"مرادف / Synonym ({detail.expansion_weight:.2f})"
                if detail.is_synonym
                else f"أصلي / Original ({detail.expansion_weight:.2f})"
            )
            field_str = ", ".join(
                f"{fname}: {val:.2f}"
                for fname, val in sorted(detail.field_contributions.items())
            ) or "—"

            values = [
                detail.term,
                kind_label,
                str(detail.tf),
                str(detail.df),
                f"{detail.idf:.6f}",
                field_str,
                f"{detail.term_score:.6f}",
            ]
            for col_idx, val in enumerate(values):
                self.term_table.setItem(row_idx, col_idx, QTableWidgetItem(val))

    def set_rocchio_delta(self, delta: Mapping[str, tuple[float, float]]) -> None:
        """Render Rocchio old-vs-new query vector weights in the delta table."""
        self._rocchio_delta = {
            str(term): (float(pair[0]), float(pair[1]))
            for term, pair in delta.items()
        }
        ordered = sorted(
            self._rocchio_delta.items(),
            key=lambda kv: (-kv[1][1], kv[0]),
        )
        self.rocchio_table.setRowCount(len(ordered))
        for row_idx, (term, (old_w, new_w)) in enumerate(ordered):
            diff = new_w - old_w
            sign = "+" if diff >= 0 else ""
            row_vals = [
                term,
                f"{old_w:.6f}",
                f"{new_w:.6f}",
                f"{sign}{diff:.6f}",
            ]
            for col_idx, val in enumerate(row_vals):
                self.rocchio_table.setItem(row_idx, col_idx, QTableWidgetItem(val))

    # ------------------------------------------------------------------ #
    # pyqtgraph Charts & Evaluation / Failure Analysis                   #
    # ------------------------------------------------------------------ #
    def plot_top_idf(
        self,
        index: InvertedIndexProtocol | None = None,
        *,
        top_n: int = 20,
    ) -> list[tuple[str, float]]:
        """Plot the top-N terms by precomputed IDF from ``index.stats.idf_table``."""
        target_index = index or self._index
        self.idf_plot.clear()
        if target_index is None or not target_index.stats.idf_table:
            return []

        top_items = sorted(
            target_index.stats.idf_table.items(),
            key=lambda kv: (-kv[1], kv[0]),
        )[: max(1, int(top_n))]

        if not top_items:
            return []

        x_vals = list(range(len(top_items)))
        heights = [float(val) for _term, val in top_items]
        labels = [term for term, _val in top_items]

        bars = pg.BarGraphItem(
            x=x_vals,
            height=heights,
            width=0.65,
            brush=pg.mkBrush("#0D9488"),
            pen=pg.mkPen("#0F766E"),
        )
        self.idf_plot.addItem(bars)

        bottom_axis = self.idf_plot.getAxis("bottom")
        if bottom_axis is not None:
            bottom_axis.setTicks([list(zip(x_vals, labels))])

        return top_items

    def set_evaluation_report(
        self,
        report: EvaluationReport,
        *,
        failures: list[FailureCase] | None = None,
    ) -> None:
        """Render model comparison bars, P-R curves, and FailureCase diagnostics."""
        self._current_report = report
        self._plot_model_comparison(report)
        self._plot_pr_curves(report)
        resolved_failures = (
            list(failures) if failures is not None else analyze_failures(report)
        )
        self.set_failure_cases(resolved_failures)

    def _plot_model_comparison(self, report: EvaluationReport) -> None:
        self.model_comp_plot.clear()
        if self.model_comp_legend is not None:
            self.model_comp_legend.clear()

        models = [m for m in ("boolean", "tfidf", "bm25") if m in report.summary]
        for extra in sorted(report.summary.keys()):
            if extra not in models:
                models.append(extra)

        if not models:
            return

        num_models = len(models)
        bar_width = 0.72 / max(1, num_models)

        for m_idx, model in enumerate(models):
            offset = (m_idx - (num_models - 1) / 2.0) * bar_width
            x_positions = [i + offset for i in range(len(_SUMMARY_METRICS))]
            metrics_map = report.summary.get(model, {})
            heights = [float(metrics_map.get(metric, 0.0)) for metric in _SUMMARY_METRICS]

            color = _MODEL_COLORS.get(model, "#475569")
            bar_item = pg.BarGraphItem(
                x=x_positions,
                height=heights,
                width=bar_width * 0.9,
                brush=pg.mkBrush(color),
                pen=pg.mkPen(color),
                name=_MODEL_LABELS.get(model, model),
            )
            self.model_comp_plot.addItem(bar_item)

        bottom_axis = self.model_comp_plot.getAxis("bottom")
        if bottom_axis is not None:
            bottom_axis.setTicks([list(enumerate(_SUMMARY_METRICS))])
        self.model_comp_plot.setYRange(0.0, 1.05)

    def _plot_pr_curves(self, report: EvaluationReport) -> None:
        self.pr_curve_plot.clear()
        if self.pr_curve_legend is not None:
            self.pr_curve_legend.clear()

        for model in sorted(report.pr_curves.keys()):
            points = report.pr_curves.get(model, [])
            if not points:
                continue
            xs = [float(r) for r, _p in points]
            ys = [float(p) for _r, p in points]
            color = _MODEL_COLORS.get(model, "#475569")
            self.pr_curve_plot.plot(
                xs,
                ys,
                pen=pg.mkPen(color=color, width=2.5),
                symbol="o",
                symbolSize=6,
                symbolBrush=pg.mkBrush(color),
                name=_MODEL_LABELS.get(model, model),
            )

        self.pr_curve_plot.setXRange(0.0, 1.02)
        self.pr_curve_plot.setYRange(0.0, 1.05)

    def set_failure_cases(self, failures: Iterable[FailureCase]) -> None:
        """Populate the Failure Analysis table from ``FailureCase`` objects."""
        self._current_failures = list(failures)
        count = len(self._current_failures)
        self.failure_summary_label.setText(
            f"حالات الفشل المرصودة: {count}  |  Flagged Failure Cases: {count}"
        )

        self.failure_table.setRowCount(count)
        for row_idx, fc in enumerate(self._current_failures):
            missed_str = ", ".join(fc.missed_doc_ids) if fc.missed_doc_ids else "—"
            vals = [
                fc.query_id,
                fc.model,
                fc.query_text,
                f"{fc.precision_at_k:.3f}",
                f"{fc.recall:.3f}",
                missed_str,
                fc.reason,
            ]
            for col_idx, val in enumerate(vals):
                self.failure_table.setItem(row_idx, col_idx, QTableWidgetItem(val))

    def run_evaluation_async(
        self,
        queries_path: Path,
        qrels_path: Path,
        *,
        k: int = 5,
    ) -> AsyncTaskRunnable | None:
        """Run ``evaluate_models`` on ``QThreadPool`` and update charts + failures."""
        if self._index is None:
            return None
        index_ref = self._index
        docs_ref = self._docs_by_id

        def _worker() -> EvaluationReport:
            return evaluate_models(
                Path(queries_path),
                Path(qrels_path),
                index_ref,
                docs_ref,
                k=k,
            )

        runnable = AsyncTaskRunnable(_worker)
        self._active_runnables.add(runnable)
        self._active_tasks += 1
        runnable.signals.result.connect(self._on_evaluation_result)
        runnable.signals.finished.connect(lambda r=runnable: self._on_eval_finished(r))
        self._thread_pool.start(runnable)
        return runnable

    def _on_evaluation_result(self, report: EvaluationReport) -> None:
        self.set_evaluation_report(report)
        self.evaluation_completed.emit(report)

    def _on_eval_finished(self, runnable: AsyncTaskRunnable) -> None:
        self._active_runnables.discard(runnable)
        self._active_tasks = max(0, self._active_tasks - 1)

    def wait_for_tasks(self, timeout_ms: int = 5000) -> bool:
        """Wait for any background evaluation task and flush Qt events."""
        deadline = time.monotonic() + (timeout_ms / 1000.0)
        app = QApplication.instance()
        while time.monotonic() < deadline:
            self._thread_pool.waitForDone(30)
            if isinstance(app, QApplication):
                app.processEvents()
            if self._active_tasks == 0:
                return True
        if isinstance(app, QApplication):
            app.processEvents()
        return self._active_tasks == 0

    # ------------------------------------------------------------------ #
    # Trace Playback Engine (Step / Next / Play / Stop on exhaustion)    #
    # ------------------------------------------------------------------ #
    @property
    def trace_history(self) -> list[TraceStep]:
        """Return all ``TraceStep`` items consumed so far."""
        return list(self._trace_history)

    @property
    def is_trace_exhausted(self) -> bool:
        return self._trace_exhausted

    @property
    def is_playing(self) -> bool:
        return self._play_timer.isActive()

    def load_trace(self, trace_iterable: Iterable[TraceStep]) -> None:
        """Load any ``trace_*`` generator/iterable for step-by-step playback."""
        self.stop_play()
        self._trace_iterator = iter(trace_iterable)
        self._trace_history.clear()
        self._trace_exhausted = False

        self.trace_list.clear()
        self.trace_payload_view.clear()
        self.step_button.setEnabled(True)
        self.next_button.setEnabled(True)
        self.play_button.setEnabled(True)
        self.reset_trace_button.setEnabled(True)
        self.play_button.setText("تشغيل / Play ⏩")
        self.trace_status_label.setText(
            "جاهز للتشغيل — اضغط خطوة أو تشغيل  |  Trace ready — click Step or Play"
        )

    @Slot()
    def step_next(self) -> TraceStep | None:
        """Advance the loaded ``trace_*`` generator by one step; stops cleanly at exhaustion."""
        if self._trace_iterator is None or self._trace_exhausted:
            self._mark_trace_exhausted()
            return None

        try:
            step = next(self._trace_iterator)
        except StopIteration:
            self._mark_trace_exhausted()
            return None

        self._trace_history.append(step)
        item = QListWidgetItem(f"#{step.step_index} [{step.stage}] — {step.description}")
        self.trace_list.addItem(item)
        self.trace_list.setCurrentRow(len(self._trace_history) - 1)
        self._render_trace_step_payload(step)

        self.trace_status_label.setText(
            f"الخطوة #{step.step_index}: {step.stage}  |  Steps consumed: {len(self._trace_history)}"
        )
        self.trace_step_advanced.emit(step)
        return step

    @Slot()
    def start_play(self) -> None:
        """Start automatic stepping via ``QTimer`` until trace exhaustion."""
        if self._trace_iterator is None or self._trace_exhausted:
            return
        if not self._play_timer.isActive():
            self._play_timer.start()
            self.play_button.setText("إيقاف مؤقت / Pause ⏸")

    @Slot()
    def stop_play(self) -> None:
        """Pause automatic playback cleanly."""
        if self._play_timer.isActive():
            self._play_timer.stop()
        self.play_button.setText("تشغيل / Play ⏩")

    @Slot()
    def toggle_play(self) -> None:
        if self._play_timer.isActive():
            self.stop_play()
        else:
            self.start_play()

    @Slot()
    def clear_trace(self) -> None:
        self.stop_play()
        self._trace_iterator = None
        self._trace_history.clear()
        self._trace_exhausted = True
        self.trace_list.clear()
        self.trace_payload_view.clear()
        self.step_button.setEnabled(False)
        self.next_button.setEnabled(False)
        self.play_button.setEnabled(False)
        self.reset_trace_button.setEnabled(False)
        self.trace_status_label.setText("لا يوجد مسار نشط  |  No active trace loaded")

    def _on_play_tick(self) -> None:
        step = self.step_next()
        if step is None:
            self.stop_play()

    def _mark_trace_exhausted(self) -> None:
        already_done = self._trace_exhausted
        self._trace_exhausted = True
        self.stop_play()
        self.step_button.setEnabled(False)
        self.next_button.setEnabled(False)
        self.play_button.setEnabled(False)
        self.trace_status_label.setText(
            f"اكتمل التشغيل ({len(self._trace_history)} خطوة)  |  "
            f"Trace completed ({len(self._trace_history)} steps)"
        )
        if not already_done:
            self.trace_exhausted.emit()

    def _on_trace_row_selected(self, row: int) -> None:
        if 0 <= row < len(self._trace_history):
            self._render_trace_step_payload(self._trace_history[row])

    def _render_trace_step_payload(self, step: TraceStep) -> None:
        formatted = json.dumps(step.payload, indent=2, ensure_ascii=False)
        self.trace_payload_view.setPlainText(
            f"Step #{step.step_index} — Stage: {step.stage}\n"
            f"Description: {step.description}\n\n"
            f"{formatted}"
        )

    def closeEvent(self, event: QCloseEvent) -> None:
        self.stop_play()
        self._thread_pool.waitForDone(3000)
        super().closeEvent(event)