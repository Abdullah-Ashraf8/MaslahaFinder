"""Search workspace panel for MaslahaFinder (GitHub Issue #14).

Provides:
* Bilingual (Arabic / English / Franco-Arabic) search bar with ``PrefixTrie``
  autocomplete (``build_trie``) and typo suggestions (``suggest_correction``).
* Model selector (BM25, Slides-Exact TF-IDF Cosine, Boolean), stemmer toggle,
  and wallet readiness blending slider (beta).
* Live metadata filter bar (Authority, Channel, Max Processing Days) routed
  exclusively through ``retrieval.engine.filter_results``.
* Scrollable ranked procedure cards with readiness progress bars, cost/days
  badges, normalization-aware highlighted snippets (``highlight_spans``),
  and ``👍`` / ``👎`` Rocchio relevance feedback buttons.
* Non-blocking ``QThreadPool`` execution for both search (``run_query``) and
  Rocchio refinement (``refine_with_feedback``).

Architectural boundary: contains zero IR math, normalization, stemming,
scoring, or filtering logic.
"""

from __future__ import annotations

import html
import time
from collections.abc import Iterable, Mapping
from typing import Any, Literal

from PySide6.QtCore import Qt, QStringListModel, QThreadPool, Signal, Slot
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QCompleter,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from core.models import (
    DocTaxonomyItem,
    InvertedIndexProtocol,
    ProcedureDoc,
    SearchResult,
)
from retrieval.engine import (
    SearchFilters,
    build_snippet,
    filter_results,
    highlight_spans,
    refine_with_feedback,
    run_query,
)
from ui.main_window import AsyncTaskRunnable, load_cairo_font

try:
    from core.preprocessing import PrefixTrie, build_trie, suggest_correction
except ImportError:  # pragma: no cover - supports split Issue #5 module layout
    try:
        from core.autocomplete import PrefixTrie, build_trie, suggest_correction
    except ImportError:  # pragma: no cover - defensive fallback
        PrefixTrie = None  # type: ignore[assignment,misc]
        build_trie = None  # type: ignore[assignment]
        suggest_correction = None  # type: ignore[assignment]

__all__ = [
    "ResultCardWidget",
    "SearchView",
]

ModelName = Literal["bm25", "tfidf", "boolean"]


def _render_highlighted_html(text: str, terms: list[str]) -> str:
    """Paint ``highlight_spans(text, terms)`` onto HTML-escaped ``text``."""
    if not text:
        return ""
    spans = highlight_spans(text, terms)
    if not spans:
        return html.escape(text)

    parts: list[str] = []
    cursor = 0
    for start, end in spans:
        if start < cursor or start >= end or end > len(text):
            continue
        if start > cursor:
            parts.append(html.escape(text[cursor:start]))
        parts.append(
            '<span style="background-color: #FEF08A; color: #102A43; font-weight: bold;">'
            f"{html.escape(text[start:end])}"
            "</span>"
        )
        cursor = end

    if cursor < len(text):
        parts.append(html.escape(text[cursor:]))
    return "".join(parts)


class ResultCardWidget(QFrame):
    """Single ranked procedure card displaying readiness, badges, snippet, and actions."""

    view_prerequisites_requested = Signal(str)
    inspect_xray_requested = Signal(object)
    feedback_toggled = Signal(str, str)  # (doc_id, "relevant" | "non_relevant" | "none")

    def __init__(
        self,
        result: SearchResult,
        *,
        rank: int,
        highlight_terms: list[str],
        feedback_state: str = "none",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.result = result
        self.doc_id = result.doc.doc_id
        self._feedback_state = feedback_state

        self.setObjectName(f"resultCard_{self.doc_id}")
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setStyleSheet(
            "QFrame { background-color: #FFFFFF; border: 1px solid #CBD5E1; "
            "border-radius: 8px; }"
        )
        self._build_ui(rank=rank, highlight_terms=highlight_terms)

    def _build_ui(self, *, rank: int, highlight_terms: list[str]) -> None:
        doc = self.result.doc
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(6)

        # Row 1: Rank + Title + Score badge
        top_row = QHBoxLayout()
        top_row.setSpacing(8)

        self.title_label = QLabel(
            f"#{rank}  {doc.title_ar}  —  {doc.title_en}",
            self,
        )
        self.title_label.setObjectName("cardTitleLabel")
        title_font = QFont(self.font())
        title_font.setPointSize(11)
        title_font.setBold(True)
        self.title_label.setFont(title_font)
        self.title_label.setWordWrap(True)
        self.title_label.setStyleSheet("color: #102A43; border: none;")

        self.score_badge = QLabel(
            f"النتيجة / Score: {self.result.final_score:.4f}",
            self,
        )
        self.score_badge.setObjectName("cardScoreBadge")
        self.score_badge.setStyleSheet(
            "background-color: #E0F2FE; color: #0369A1; border: 1px solid #BAE6FD; "
            "border-radius: 4px; padding: 3px 8px; font-weight: bold;"
        )

        top_row.addWidget(self.title_label, 1)
        top_row.addWidget(self.score_badge, 0)
        layout.addLayout(top_row)

        # Row 2: Authority, Channel, Days & Fee badges
        meta_row = QHBoxLayout()
        meta_row.setSpacing(8)

        self.authority_label = QLabel(
            f"الجهة: {doc.authority}  |  القناة: {doc.channel}",
            self,
        )
        self.authority_label.setObjectName("cardMetaLabel")
        self.authority_label.setWordWrap(True)
        self.authority_label.setStyleSheet("color: #486581; border: none;")

        self.days_badge = QLabel(
            f"⏱ {doc.processing_days} يوم / days",
            self,
        )
        self.days_badge.setObjectName("cardDaysBadge")
        self.days_badge.setStyleSheet(
            "background-color: #FEF3C7; color: #92400E; border: 1px solid #FDE68A; "
            "border-radius: 4px; padding: 2px 8px; font-weight: bold;"
        )

        self.fee_badge = QLabel(
            f"💰 {doc.fee_egp:.0f} ج.م / EGP",
            self,
        )
        self.fee_badge.setObjectName("cardFeeBadge")
        self.fee_badge.setStyleSheet(
            "background-color: #DCFCE7; color: #166534; border: 1px solid #BBF7D0; "
            "border-radius: 4px; padding: 2px 8px; font-weight: bold;"
        )

        meta_row.addWidget(self.authority_label, 1)
        meta_row.addWidget(self.days_badge, 0)
        meta_row.addWidget(self.fee_badge, 0)
        layout.addLayout(meta_row)

        # Row 3: Highlighted snippet
        raw_snippet = self.result.snippet or build_snippet(doc, highlight_terms)
        self.snippet_label = QLabel(self)
        self.snippet_label.setObjectName("cardSnippetLabel")
        self.snippet_label.setTextFormat(Qt.TextFormat.RichText)
        self.snippet_label.setWordWrap(True)
        self.snippet_label.setStyleSheet(
            "color: #334E68; background-color: #F8FAFC; border: 1px solid #E2E8F0; "
            "border-radius: 4px; padding: 6px 8px;"
        )
        self.snippet_label.setText(_render_highlighted_html(raw_snippet, highlight_terms))
        layout.addWidget(self.snippet_label)

        # Row 4: Readiness bar + Action buttons
        bottom_row = QHBoxLayout()
        bottom_row.setSpacing(8)

        readiness_pct = max(0, min(100, int(round(self.result.readiness_score * 100))))
        owned_count = len(self.result.owned_doc_ids)
        total_req = owned_count + len(self.result.missing_doc_ids)

        self.readiness_bar = QProgressBar(self)
        self.readiness_bar.setObjectName("cardReadinessBar")
        self.readiness_bar.setRange(0, 100)
        self.readiness_bar.setValue(readiness_pct)
        self.readiness_bar.setMinimumWidth(170)
        self.readiness_bar.setMaximumWidth(230)
        self.readiness_bar.setFormat(
            f"الجاهزية / Readiness: {readiness_pct}% ({owned_count}/{total_req})"
        )

        self.like_button = QPushButton("👍 ملائم", self)
        self.like_button.setObjectName("cardLikeButton")
        self.like_button.setCheckable(True)
        self.like_button.setChecked(self._feedback_state == "relevant")
        self.like_button.clicked.connect(self._on_like_clicked)

        self.dislike_button = QPushButton("👎 غير ملائم", self)
        self.dislike_button.setObjectName("cardDislikeButton")
        self.dislike_button.setCheckable(True)
        self.dislike_button.setChecked(self._feedback_state == "non_relevant")
        self.dislike_button.clicked.connect(self._on_dislike_clicked)

        self.prereq_button = QPushButton("المتطلبات / Prerequisites", self)
        self.prereq_button.setObjectName("cardPrereqButton")
        self.prereq_button.setStyleSheet(
            "QPushButton { background-color: #0D9488; color: #FFFFFF; border: none; "
            "border-radius: 4px; padding: 5px 10px; font-weight: bold; }"
            "QPushButton:hover { background-color: #0F766E; }"
        )
        self.prereq_button.clicked.connect(
            lambda: self.view_prerequisites_requested.emit(self.doc_id)
        )

        self.xray_button = QPushButton("X-Ray", self)
        self.xray_button.setObjectName("cardXrayButton")
        self.xray_button.clicked.connect(
            lambda: self.inspect_xray_requested.emit(self.result)
        )

        bottom_row.addWidget(self.readiness_bar, 0)
        bottom_row.addStretch(1)
        bottom_row.addWidget(self.like_button, 0)
        bottom_row.addWidget(self.dislike_button, 0)
        bottom_row.addWidget(self.xray_button, 0)
        bottom_row.addWidget(self.prereq_button, 0)
        layout.addLayout(bottom_row)

    def _on_like_clicked(self, checked: bool) -> None:
        if checked:
            self.dislike_button.blockSignals(True)
            self.dislike_button.setChecked(False)
            self.dislike_button.blockSignals(False)
            self._feedback_state = "relevant"
        else:
            self._feedback_state = "none"
        self.feedback_toggled.emit(self.doc_id, self._feedback_state)

    def _on_dislike_clicked(self, checked: bool) -> None:
        if checked:
            self.like_button.blockSignals(True)
            self.like_button.setChecked(False)
            self.like_button.blockSignals(False)
            self._feedback_state = "non_relevant"
        else:
            self._feedback_state = "none"
        self.feedback_toggled.emit(self.doc_id, self._feedback_state)


class SearchView(QWidget):
    """Interactive search workspace with autocomplete, filters, cards, and Rocchio."""

    results_updated = Signal(object)              # list[SearchResult] (filtered)
    procedure_selected = Signal(str)              # doc_id
    inspect_result_requested = Signal(object)     # SearchResult
    search_executed = Signal(str, str, object)    # (query, model, list[SearchResult])
    feedback_refined = Signal(object, object)     # (list[SearchResult], delta_map)
    status_message = Signal(str)

    def __init__(
        self,
        index: InvertedIndexProtocol | None = None,
        docs_by_id: Mapping[str, ProcedureDoc] | None = None,
        taxonomy: Mapping[str, DocTaxonomyItem] | None = None,
        *,
        owned_doc_ids: Iterable[str] | None = None,
        thread_pool: QThreadPool | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("searchView")
        self.setFont(load_cairo_font(10))

        self._thread_pool = thread_pool or QThreadPool.globalInstance()
        self._active_runnables: set[AsyncTaskRunnable] = set()
        self._active_tasks = 0
        self._request_seq = 0

        self._index: InvertedIndexProtocol | None = index
        self._docs_by_id: dict[str, ProcedureDoc] = dict(docs_by_id) if docs_by_id else {}
        self._taxonomy: dict[str, DocTaxonomyItem] = dict(taxonomy) if taxonomy else {}
        self._owned_doc_ids: set[str] = set(owned_doc_ids) if owned_doc_ids else set()
        self._trie: Any = None

        self._last_query: str = ""
        self._last_model: ModelName = "bm25"
        self._raw_results: list[SearchResult] = []
        self._displayed_results: list[SearchResult] = []
        self._cards: list[ResultCardWidget] = []
        self._relevant_ids: set[str] = set()
        self._non_relevant_ids: set[str] = set()
        self._last_delta: dict[str, tuple[float, float]] = {}
        self._suggested_query: str = ""

        self._build_ui()
        if self._index is not None:
            self.set_context(
                self._index,
                self._docs_by_id,
                self._taxonomy,
                owned_doc_ids=self._owned_doc_ids,
            )

    # ------------------------------------------------------------------ #
    # UI Construction                                                    #
    # ------------------------------------------------------------------ #
    def _build_ui(self) -> None:
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(12, 12, 12, 12)
        root_layout.setSpacing(8)

        # 1. Search Input Row
        search_row = QHBoxLayout()
        search_row.setSpacing(8)

        self.query_input = QLineEdit(self)
        self.query_input.setObjectName("searchQueryInput")
        self.query_input.setClearButtonEnabled(True)
        self.query_input.setPlaceholderText(
            "ابحث بالعربية أو الإنجليزية أو الفرانكو (مثال: تأجيل تجنيد، tagneed، passport)..."
        )
        self.query_input.textChanged.connect(self.update_autocomplete)
        self.query_input.returnPressed.connect(self.trigger_search)

        self._completer_model = QStringListModel(self)
        self.completer = QCompleter(self._completer_model, self)
        self.completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self.completer.setFilterMode(Qt.MatchFlag.MatchContains)
        self.completer.setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
        self.query_input.setCompleter(self.completer)

        self.model_combo = QComboBox(self)
        self.model_combo.setObjectName("searchModelCombo")
        self.model_combo.addItem("BM25 (الافتراضي)", "bm25")
        self.model_combo.addItem("TF-IDF Cosine", "tfidf")
        self.model_combo.addItem("Boolean (منطقي)", "boolean")

        self.stemmer_checkbox = QCheckBox("تجذير / Stemmer", self)
        self.stemmer_checkbox.setObjectName("searchStemmerCheckbox")
        self.stemmer_checkbox.setChecked(True)

        self.search_button = QPushButton("بحث  |  Search", self)
        self.search_button.setObjectName("searchSubmitButton")
        self.search_button.setStyleSheet(
            "QPushButton { background-color: #102A43; color: #FFFFFF; border: none; "
            "border-radius: 6px; padding: 7px 16px; font-weight: bold; }"
            "QPushButton:hover { background-color: #243B53; }"
        )
        self.search_button.clicked.connect(self.trigger_search)

        search_row.addWidget(self.query_input, 1)
        search_row.addWidget(self.model_combo, 0)
        search_row.addWidget(self.stemmer_checkbox, 0)
        search_row.addWidget(self.search_button, 0)
        root_layout.addLayout(search_row)

        # 2. Filters & Wallet Beta Row
        filter_frame = QFrame(self)
        filter_frame.setObjectName("searchFilterBar")
        filter_frame.setStyleSheet(
            "QFrame#searchFilterBar { background-color: #F1F5F9; border: 1px solid #CBD5E1; "
            "border-radius: 6px; }"
        )
        filter_row = QHBoxLayout(filter_frame)
        filter_row.setContentsMargins(10, 6, 10, 6)
        filter_row.setSpacing(8)

        filter_row.addWidget(QLabel("الجهة / Authority:", filter_frame))
        self.authority_combo = QComboBox(filter_frame)
        self.authority_combo.setObjectName("filterAuthorityCombo")
        self.authority_combo.addItem("الكل / All", "")
        self.authority_combo.currentIndexChanged.connect(self.apply_active_filters)
        filter_row.addWidget(self.authority_combo, 1)

        filter_row.addWidget(QLabel("القناة / Channel:", filter_frame))
        self.channel_combo = QComboBox(filter_frame)
        self.channel_combo.setObjectName("filterChannelCombo")
        self.channel_combo.addItem("الكل / All", "")
        self.channel_combo.currentIndexChanged.connect(self.apply_active_filters)
        filter_row.addWidget(self.channel_combo, 1)

        filter_row.addWidget(QLabel("أقصى مدة (أيام) / Max Days:", filter_frame))
        self.max_days_spin = QSpinBox(filter_frame)
        self.max_days_spin.setObjectName("filterMaxDaysSpin")
        self.max_days_spin.setRange(0, 365)
        self.max_days_spin.setSpecialValueText("الكل / Any")
        self.max_days_spin.setValue(0)
        self.max_days_spin.valueChanged.connect(self.apply_active_filters)
        filter_row.addWidget(self.max_days_spin, 0)

        self.beta_label = QLabel("وزن المحفظة β: 0.00", filter_frame)
        self.beta_label.setObjectName("walletBetaLabel")
        self.beta_slider = QSlider(Qt.Orientation.Horizontal, filter_frame)
        self.beta_slider.setObjectName("walletBetaSlider")
        self.beta_slider.setRange(0, 100)
        self.beta_slider.setValue(0)
        self.beta_slider.setFixedWidth(100)
        self.beta_slider.valueChanged.connect(self._on_beta_slider_changed)
        filter_row.addWidget(self.beta_label, 0)
        filter_row.addWidget(self.beta_slider, 0)

        self.clear_filters_button = QPushButton("مسح الفلاتر / Reset", filter_frame)
        self.clear_filters_button.setObjectName("clearFiltersButton")
        self.clear_filters_button.clicked.connect(self.clear_filters)
        filter_row.addWidget(self.clear_filters_button, 0)

        root_layout.addWidget(filter_frame)

        # 3. "Did you mean...?" Banner
        self.did_you_mean_banner = QFrame(self)
        self.did_you_mean_banner.setObjectName("didYouMeanBanner")
        self.did_you_mean_banner.setStyleSheet(
            "QFrame#didYouMeanBanner { background-color: #FFFBEB; border: 1px solid #FDE68A; "
            "border-radius: 6px; }"
        )
        dym_layout = QHBoxLayout(self.did_you_mean_banner)
        dym_layout.setContentsMargins(10, 6, 10, 6)
        dym_layout.setSpacing(8)

        self.did_you_mean_label = QLabel(self.did_you_mean_banner)
        self.did_you_mean_label.setObjectName("didYouMeanLabel")
        self.did_you_mean_label.setStyleSheet("color: #92400E; font-weight: bold; border: none;")

        self.did_you_mean_button = QPushButton(self.did_you_mean_banner)
        self.did_you_mean_button.setObjectName("didYouMeanButton")
        self.did_you_mean_button.setStyleSheet(
            "QPushButton { background-color: #D97706; color: #FFFFFF; border: none; "
            "border-radius: 4px; padding: 4px 10px; font-weight: bold; }"
        )
        self.did_you_mean_button.clicked.connect(self._apply_spelling_suggestion)

        dym_layout.addWidget(self.did_you_mean_label, 1)
        dym_layout.addWidget(self.did_you_mean_button, 0)
        self.did_you_mean_banner.setVisible(False)
        root_layout.addWidget(self.did_you_mean_banner)

        # 4. Rocchio Feedback & Status Bar
        feedback_row = QHBoxLayout()
        feedback_row.setSpacing(8)

        self.results_summary_label = QLabel(
            "أدخل استعلاماً للبدء  |  Enter a query to search",
            self,
        )
        self.results_summary_label.setObjectName("searchResultsSummaryLabel")
        summary_font = QFont(self.font())
        summary_font.setBold(True)
        self.results_summary_label.setFont(summary_font)

        self.feedback_status_label = QLabel("👍 0  |  👎 0", self)
        self.feedback_status_label.setObjectName("rocchioFeedbackStatusLabel")

        self.refine_button = QPushButton("تحسين بـ Rocchio  |  Refine", self)
        self.refine_button.setObjectName("rocchioRefineButton")
        self.refine_button.setEnabled(False)
        self.refine_button.clicked.connect(self.trigger_rocchio_refinement)

        self.reset_feedback_button = QPushButton("مسح التقييم / Clear", self)
        self.reset_feedback_button.setObjectName("rocchioResetButton")
        self.reset_feedback_button.setEnabled(False)
        self.reset_feedback_button.clicked.connect(self.clear_feedback)

        self.busy_bar = QProgressBar(self)
        self.busy_bar.setObjectName("searchBusyBar")
        self.busy_bar.setRange(0, 0)
        self.busy_bar.setFixedWidth(120)
        self.busy_bar.setVisible(False)

        feedback_row.addWidget(self.results_summary_label, 1)
        feedback_row.addWidget(self.busy_bar, 0)
        feedback_row.addWidget(self.feedback_status_label, 0)
        feedback_row.addWidget(self.refine_button, 0)
        feedback_row.addWidget(self.reset_feedback_button, 0)
        root_layout.addLayout(feedback_row)

        # 5. Scrollable Ranked Results Container
        self.results_scroll = QScrollArea(self)
        self.results_scroll.setObjectName("searchResultsScrollArea")
        self.results_scroll.setWidgetResizable(True)
        self.results_scroll.setFrameShape(QFrame.Shape.NoFrame)

        self.cards_host = QWidget(self.results_scroll)
        self.cards_host.setObjectName("searchCardsHost")
        self.cards_layout = QVBoxLayout(self.cards_host)
        self.cards_layout.setContentsMargins(0, 4, 0, 4)
        self.cards_layout.setSpacing(10)
        self.cards_layout.addStretch(1)

        self.results_scroll.setWidget(self.cards_host)
        root_layout.addWidget(self.results_scroll, 1)

    # ------------------------------------------------------------------ #
    # Context Wiring & Accessors                                         #
    # ------------------------------------------------------------------ #
    def set_context(
        self,
        index: InvertedIndexProtocol,
        docs_by_id: Mapping[str, ProcedureDoc],
        taxonomy: Mapping[str, DocTaxonomyItem],
        *,
        owned_doc_ids: Iterable[str] | None = None,
    ) -> None:
        """Bind index, procedure corpus, and taxonomy, rebuilding trie & filter dropdowns."""
        self._index = index
        self._docs_by_id = dict(docs_by_id)
        self._taxonomy = dict(taxonomy)
        if owned_doc_ids is not None:
            self._owned_doc_ids = set(owned_doc_ids)

        self._rebuild_trie()
        self._populate_filter_options()

    def _rebuild_trie(self) -> None:
        if self._index is None or build_trie is None:
            self._trie = None
            return
        self._trie = build_trie(
            self._index,
            list(self._docs_by_id.values()),
            self._taxonomy,
        )

    def _populate_filter_options(self) -> None:
        authorities = sorted(
            {doc.authority.strip() for doc in self._docs_by_id.values() if doc.authority.strip()}
        )
        channels: set[str] = set()
        for doc in self._docs_by_id.values():
            raw = doc.channel.strip()
            if raw:
                channels.add(raw)
                for part in raw.split("/"):
                    cleaned = part.strip()
                    if cleaned:
                        channels.add(cleaned)

        self.authority_combo.blockSignals(True)
        self.authority_combo.clear()
        self.authority_combo.addItem("الكل / All", "")
        for auth in authorities:
            self.authority_combo.addItem(auth, auth)
        self.authority_combo.blockSignals(False)

        self.channel_combo.blockSignals(True)
        self.channel_combo.clear()
        self.channel_combo.addItem("الكل / All", "")
        for ch in sorted(channels):
            self.channel_combo.addItem(ch, ch)
        self.channel_combo.blockSignals(False)

    @property
    def current_results(self) -> list[SearchResult]:
        """Return currently displayed (filtered) ``SearchResult`` list."""
        return list(self._displayed_results)

    @property
    def result_cards(self) -> list[ResultCardWidget]:
        """Return currently rendered ``ResultCardWidget`` instances in display order."""
        return list(self._cards)

    @property
    def last_rocchio_delta(self) -> dict[str, tuple[float, float]]:
        return dict(self._last_delta)

    def current_model(self) -> ModelName:
        data = self.model_combo.currentData()
        return data if data in {"bm25", "tfidf", "boolean"} else "bm25"

    def set_model(self, model: ModelName) -> None:
        idx = self.model_combo.findData(model)
        if idx != -1:
            self.model_combo.setCurrentIndex(idx)

    def current_beta(self) -> float:
        return self.beta_slider.value() / 100.0

    def set_beta(self, beta: float) -> None:
        clamped = max(0, min(100, int(round(beta * 100))))
        self.beta_slider.setValue(clamped)

    def current_filters(self) -> SearchFilters:
        auth = str(self.authority_combo.currentData() or "").strip()
        chan = str(self.channel_combo.currentData() or "").strip()
        days_val = self.max_days_spin.value()
        return SearchFilters(
            authorities=frozenset({auth}) if auth else frozenset(),
            channels=frozenset({chan}) if chan else frozenset(),
            max_days=days_val if days_val > 0 else None,
        )

    def autocomplete_suggestions(self) -> list[str]:
        return list(self._completer_model.stringList())

    # ------------------------------------------------------------------ #
    # Autocomplete & Typo Suggestion (delegated to core.preprocessing)   #
    # ------------------------------------------------------------------ #
    @Slot(str)
    def update_autocomplete(self, text: str) -> list[str]:
        """Query ``PrefixTrie.autocomplete`` for live Arabic/English/Franco typing."""
        prefix = text.strip()
        if not prefix or self._trie is None:
            self._completer_model.setStringList([])
            return []

        suggestions = list(self._trie.autocomplete(prefix, limit=8))
        if not suggestions and " " in prefix:
            last_word = prefix.split()[-1]
            suggestions = list(self._trie.autocomplete(last_word, limit=8))

        self._completer_model.setStringList(suggestions)
        return suggestions

    def check_spelling_suggestion(self, query: str) -> str | None:
        """Ask ``suggest_correction`` for a closer query if tokens are out-of-vocabulary."""
        if self._index is None or suggest_correction is None:
            return None
        cleaned = query.strip()
        if not cleaned:
            return None

        vocab = self._index.vocabulary()
        if not vocab:
            return None

        tokens = cleaned.split()
        changed = False
        rebuilt: list[str] = []
        for tok in tokens:
            if tok in vocab or tok.lower() in vocab or len(tok) < 3:
                rebuilt.append(tok)
                continue
            suggestion = suggest_correction(tok, vocab, max_distance=2)
            if suggestion is not None and suggestion != tok:
                rebuilt.append(suggestion)
                changed = True
            else:
                rebuilt.append(tok)

        if not changed:
            return None
        candidate = " ".join(rebuilt)
        return candidate if candidate != cleaned else None

    def _update_did_you_mean_banner(self, query: str, results: list[SearchResult]) -> None:
        suggestion = self.check_spelling_suggestion(query)
        if not suggestion:
            self._suggested_query = ""
            self.did_you_mean_banner.setVisible(False)
            return

        # Show banner when zero hits OR when the suggested term appears in recovered hits
        matched_vocab = {term for res in results for term in res.matched_terms}
        suggested_tokens = set(suggestion.split())
        if not results or bool(suggested_tokens & matched_vocab):
            self._suggested_query = suggestion
            self.did_you_mean_label.setText(
                f"هل تقصد / Did you mean: «{suggestion}»؟"
            )
            self.did_you_mean_button.setText(f"بحث عن: {suggestion}")
            self.did_you_mean_banner.setVisible(True)
        else:
            self._suggested_query = ""
            self.did_you_mean_banner.setVisible(False)

    @Slot()
    def _apply_spelling_suggestion(self) -> None:
        if not self._suggested_query:
            return
        self.query_input.setText(self._suggested_query)
        self.trigger_search()

    # ------------------------------------------------------------------ #
    # Asynchronous Search & Rocchio Execution (QThreadPool)              #
    # ------------------------------------------------------------------ #
    @Slot()
    def trigger_search(self) -> None:
        """Dispatch ``retrieval.engine.run_query`` on ``QThreadPool`` without blocking UI."""
        query = self.query_input.text().strip()
        self._last_query = query
        self._last_model = self.current_model()

        if not query or self._index is None:
            self._raw_results = []
            self._displayed_results = []
            self.did_you_mean_banner.setVisible(False)
            self._render_cards([], highlight_terms=[])
            self.results_summary_label.setText(
                "أدخل استعلاماً للبدء  |  Enter a query to search"
            )
            self.results_updated.emit([])
            return

        self._request_seq += 1
        seq = self._request_seq
        model = self._last_model
        use_stemmer = self.stemmer_checkbox.isChecked()
        beta = self.current_beta()
        owned_snapshot = set(self._owned_doc_ids)
        index_ref = self._index
        docs_ref = self._docs_by_id

        def _worker() -> list[SearchResult]:
            return run_query(
                query,
                index_ref,
                docs_ref,
                model=model,
                owned_doc_ids=owned_snapshot,
                beta=beta,
                filters=None,  # filters applied interactively via engine.filter_results
                use_stemmer=use_stemmer,
                limit=50,
            )

        self._submit_worker(
            _worker,
            on_result=lambda res, s=seq, q=query, m=model: self._on_search_complete(s, q, m, res),
            on_error=lambda err, s=seq: self._on_worker_error(s, err),
        )

    def _on_search_complete(
        self,
        seq: int,
        query: str,
        model: ModelName,
        results: list[SearchResult],
    ) -> None:
        if seq != self._request_seq:
            return
        self._raw_results = list(results)
        self._update_did_you_mean_banner(query, self._raw_results)
        self.apply_active_filters()
        self.search_executed.emit(query, model, list(self._displayed_results))

    @Slot()
    def trigger_rocchio_refinement(self) -> None:
        """Dispatch ``retrieval.engine.refine_with_feedback`` on ``QThreadPool``."""
        query = self._last_query or self.query_input.text().strip()
        if not query or self._index is None:
            return
        if not self._relevant_ids and not self._non_relevant_ids:
            return

        self._request_seq += 1
        seq = self._request_seq
        rel_ids = sorted(self._relevant_ids)
        non_rel_ids = sorted(self._non_relevant_ids)
        use_stemmer = self.stemmer_checkbox.isChecked()
        index_ref = self._index
        docs_ref = self._docs_by_id

        def _worker() -> tuple[list[SearchResult], dict[str, tuple[float, float]]]:
            return refine_with_feedback(
                query,
                index_ref,
                docs_ref,
                rel_ids,
                non_rel_ids,
                use_stemmer=use_stemmer,
                limit=50,
            )

        self._submit_worker(
            _worker,
            on_result=lambda payload, s=seq: self._on_rocchio_complete(s, payload),
            on_error=lambda err, s=seq: self._on_worker_error(s, err),
        )

    def _on_rocchio_complete(
        self,
        seq: int,
        payload: tuple[list[SearchResult], dict[str, tuple[float, float]]],
    ) -> None:
        if seq != self._request_seq:
            return
        results, delta = payload
        self._raw_results = list(results)
        self._last_delta = dict(delta)
        self.apply_active_filters()
        self.feedback_refined.emit(list(self._displayed_results), dict(self._last_delta))
        self.status_message.emit(
            f"تم تحسين النتائج بـ Rocchio ({len(self._displayed_results)} نتيجة)"
        )

    def _on_worker_error(self, seq: int, error_msg: str) -> None:
        if seq != self._request_seq:
            return
        self.results_summary_label.setText(f"خطأ في الاستعلام / Query error: {error_msg}")
        self.status_message.emit(error_msg)

    def _submit_worker(
        self,
        fn: Any,
        *,
        on_result: Any,
        on_error: Any,
    ) -> AsyncTaskRunnable:
        runnable = AsyncTaskRunnable(fn)
        self._active_runnables.add(runnable)
        self._active_tasks += 1
        self.busy_bar.setVisible(True)
        self.search_button.setEnabled(False)
        self.refine_button.setEnabled(False)

        runnable.signals.result.connect(on_result)
        runnable.signals.error.connect(on_error)
        runnable.signals.finished.connect(lambda r=runnable: self._on_worker_finished(r))
        self._thread_pool.start(runnable)
        return runnable

    def _on_worker_finished(self, runnable: AsyncTaskRunnable) -> None:
        self._active_runnables.discard(runnable)
        self._active_tasks = max(0, self._active_tasks - 1)
        if self._active_tasks == 0:
            self.busy_bar.setVisible(False)
            self.search_button.setEnabled(True)
            self._refresh_feedback_controls()

    def wait_for_tasks(self, timeout_ms: int = 5000) -> bool:
        """Wait for background worker tasks and flush queued Qt signals (for tests)."""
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
    # Interactive Filters, Wallet Sync & Card Rendering                  #
    # ------------------------------------------------------------------ #
    @Slot()
    def apply_active_filters(self) -> list[SearchResult]:
        """Filter ``_raw_results`` through ``retrieval.engine.filter_results`` and re-render."""
        filters = self.current_filters()
        self._displayed_results = filter_results(self._raw_results, filters)

        query_terms = [t for t in self._last_query.split() if t]
        self._render_cards(self._displayed_results, highlight_terms=query_terms)

        total_raw = len(self._raw_results)
        total_shown = len(self._displayed_results)
        if total_raw == total_shown:
            self.results_summary_label.setText(
                f"عدد النتائج: {total_shown}  |  Results: {total_shown}"
            )
        else:
            self.results_summary_label.setText(
                f"المعروض: {total_shown} من {total_raw}  |  Showing {total_shown} of {total_raw}"
            )

        self.results_updated.emit(list(self._displayed_results))
        return list(self._displayed_results)

    @Slot()
    def clear_filters(self) -> None:
        """Reset all metadata filters and re-display unfiltered results."""
        self.authority_combo.blockSignals(True)
        self.channel_combo.blockSignals(True)
        self.max_days_spin.blockSignals(True)

        self.authority_combo.setCurrentIndex(0)
        self.channel_combo.setCurrentIndex(0)
        self.max_days_spin.setValue(0)

        self.authority_combo.blockSignals(False)
        self.channel_combo.blockSignals(False)
        self.max_days_spin.blockSignals(False)
        self.apply_active_filters()

    @Slot(int)
    def _on_beta_slider_changed(self, value: int) -> None:
        beta = value / 100.0
        self.beta_label.setText(f"وزن المحفظة β: {beta:.2f}")
        if self._last_query:
            self.trigger_search()

    @Slot(object)
    def on_wallet_changed(self, owned_doc_ids: Iterable[str]) -> None:
        """Synchronize wallet ownership and re-run active search if present."""
        self._owned_doc_ids = set(owned_doc_ids)
        if self._last_query:
            self.trigger_search()

    @Slot(str, str)
    def _on_card_feedback_toggled(self, doc_id: str, state: str) -> None:
        self._relevant_ids.discard(doc_id)
        self._non_relevant_ids.discard(doc_id)
        if state == "relevant":
            self._relevant_ids.add(doc_id)
        elif state == "non_relevant":
            self._non_relevant_ids.add(doc_id)
        self._refresh_feedback_controls()

    @Slot()
    def clear_feedback(self) -> None:
        self._relevant_ids.clear()
        self._non_relevant_ids.clear()
        self._last_delta.clear()
        self._refresh_feedback_controls()
        if self._last_query:
            self.trigger_search()

    def _refresh_feedback_controls(self) -> None:
        has_feedback = bool(self._relevant_ids or self._non_relevant_ids)
        self.feedback_status_label.setText(
            f"👍 {len(self._relevant_ids)}  |  👎 {len(self._non_relevant_ids)}"
        )
        self.refine_button.setEnabled(has_feedback and self._active_tasks == 0)
        self.reset_feedback_button.setEnabled(has_feedback)

    def _render_cards(
        self,
        results: list[SearchResult],
        *,
        highlight_terms: list[str],
    ) -> None:
        while self.cards_layout.count() > 0:
            item = self.cards_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._cards.clear()

        if not results:
            empty_label = QLabel(
                "لا توجد نتائج مطابقة للبحث أو الفلاتر الحالية  |  "
                "No procedures matched the query or active filters.",
                self.cards_host,
            )
            empty_label.setObjectName("emptySearchResultsLabel")
            empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            empty_label.setStyleSheet("color: #627D98; padding: 24px;")
            self.cards_layout.addWidget(empty_label)
            self.cards_layout.addStretch(1)
            return

        for idx, res in enumerate(results, start=1):
            fb_state = (
                "relevant"
                if res.doc.doc_id in self._relevant_ids
                else ("non_relevant" if res.doc.doc_id in self._non_relevant_ids else "none")
            )
            terms_for_card = list(dict.fromkeys([*res.matched_terms, *highlight_terms]))
            card = ResultCardWidget(
                res,
                rank=idx,
                highlight_terms=terms_for_card,
                feedback_state=fb_state,
                parent=self.cards_host,
            )
            card.view_prerequisites_requested.connect(self.procedure_selected.emit)
            card.inspect_xray_requested.connect(self.inspect_result_requested.emit)
            card.feedback_toggled.connect(self._on_card_feedback_toggled)
            self.cards_layout.addWidget(card)
            self._cards.append(card)

        self.cards_layout.addStretch(1)