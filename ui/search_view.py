"""Search workspace widget for MaslahaFinder (Issue #14).

Strict UI boundary: this module performs zero IR math, normalization, stemming,
scoring, or filtering logic. All retrieval operations delegate strictly to
``retrieval.engine`` and ``core.preprocessing``.
"""

from __future__ import annotations

import html
from collections.abc import Iterable
from typing import Any, Literal

from PySide6.QtCore import (
    QCoreApplication,
    QDeadlineTimer,
    QObject,
    QRunnable,
    QStringListModel,
    Qt,
    QThreadPool,
    Signal,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QCompleter,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

import core.preprocessing as _preprocessing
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

_build_trie = getattr(_preprocessing, "build_trie", None)
_suggest_correction = getattr(_preprocessing, "suggest_correction", None)


def _render_highlighted_html(text: str, spans: list[tuple[int, int]]) -> str:
    """Safely render ``text`` with ``spans`` wrapped in highlight markup."""
    if not text:
        return ""
    length = len(text)
    valid = sorted(
        (max(0, min(start, length)), max(0, min(end, length)))
        for start, end in spans
        if start < end
    )
    merged: list[tuple[int, int]] = []
    for start, end in valid:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))

    parts: list[str] = []
    cursor = 0
    for start, end in merged:
        if start > cursor:
            parts.append(html.escape(text[cursor:start]))
        parts.append(
            '<span style="background-color: #FEF08A; color: #1E293B; '
            'font-weight: 700; padding: 0 2px; border-radius: 2px;">'
            f"{html.escape(text[start:end])}</span>"
        )
        cursor = end
    if cursor < length:
        parts.append(html.escape(text[cursor:]))
    return "".join(parts)


class _WorkerSignals(QObject):
    """Qt signals emitted by background search and Rocchio QRunnables."""

    search_finished = Signal(int, str, object)
    rocchio_finished = Signal(int, str, object, object)
    failed = Signal(int, str)


class _SearchWorker(QRunnable):
    """Background worker calling ``retrieval.engine.run_query``."""

    def __init__(
        self,
        request_id: int,
        query: str,
        index: InvertedIndexProtocol,
        docs_by_id: dict[str, ProcedureDoc],
        *,
        model: Literal["boolean", "tfidf", "bm25"],
        owned_doc_ids: set[str],
        beta: float,
        use_stemmer: bool,
        limit: int,
        signals: _WorkerSignals,
    ) -> None:
        super().__init__()
        self.setAutoDelete(True)
        self._request_id = request_id
        self._query = query
        self._index = index
        self._docs_by_id = docs_by_id
        self._model = model
        self._owned_doc_ids = set(owned_doc_ids)
        self._beta = beta
        self._use_stemmer = use_stemmer
        self._limit = limit
        self._signals = signals

    def run(self) -> None:
        try:
            results = run_query(
                self._query,
                self._index,
                self._docs_by_id,
                model=self._model,
                owned_doc_ids=self._owned_doc_ids,
                beta=self._beta,
                filters=None,
                use_stemmer=self._use_stemmer,
                limit=self._limit,
            )
        except Exception as exc:
            self._signals.failed.emit(self._request_id, f"{type(exc).__name__}: {exc}")
            return
        self._signals.search_finished.emit(self._request_id, self._query, results)


class _RocchioWorker(QRunnable):
    """Background worker calling ``retrieval.engine.refine_with_feedback``."""

    def __init__(
        self,
        request_id: int,
        query: str,
        index: InvertedIndexProtocol,
        docs_by_id: dict[str, ProcedureDoc],
        relevant_doc_ids: list[str],
        non_relevant_doc_ids: list[str],
        *,
        use_stemmer: bool,
        limit: int,
        signals: _WorkerSignals,
    ) -> None:
        super().__init__()
        self.setAutoDelete(True)
        self._request_id = request_id
        self._query = query
        self._index = index
        self._docs_by_id = docs_by_id
        self._relevant_doc_ids = list(relevant_doc_ids)
        self._non_relevant_doc_ids = list(non_relevant_doc_ids)
        self._use_stemmer = use_stemmer
        self._limit = limit
        self._signals = signals

    def run(self) -> None:
        try:
            results, deltas = refine_with_feedback(
                self._query,
                self._index,
                self._docs_by_id,
                self._relevant_doc_ids,
                self._non_relevant_doc_ids,
                use_stemmer=self._use_stemmer,
                limit=self._limit,
            )
        except Exception as exc:
            self._signals.failed.emit(self._request_id, f"{type(exc).__name__}: {exc}")
            return
        self._signals.rocchio_finished.emit(
            self._request_id, self._query, results, deltas
        )


class ProcedureCard(QFrame):
    """Ranked result card displaying readiness bar, badges, snippet, and feedback."""

    feedback_toggled = Signal(str, object)  # (doc_id, True | False | None)
    prerequisites_clicked = Signal(object)  # ProcedureDoc

    def __init__(
        self,
        result: SearchResult,
        *,
        feedback_state: bool | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.result = result
        self.doc_id = result.doc.doc_id
        self.setObjectName("procedureCard")
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setStyleSheet(
            "QFrame#procedureCard {"
            "  background-color: #FFFFFF;"
            "  border: 1px solid #CBD5E1;"
            "  border-radius: 8px;"
            "  padding: 10px;"
            "}"
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(6)

        # Header row: Bilingual titles + score badge
        header_row = QHBoxLayout()
        header_row.setSpacing(8)

        title_text = f"{result.doc.title_ar}  —  {result.doc.title_en}"
        self.title_label = QLabel(title_text, self)
        self.title_label.setObjectName("cardTitleLabel")
        self.title_label.setWordWrap(True)
        self.title_label.setStyleSheet("font-weight: 700; font-size: 13px; color: #0F172A;")
        header_row.addWidget(self.title_label, 1)

        self.score_label = QLabel(
            f"Final: {result.final_score:.3f} (IR: {result.ir_score:.3f})",
            self,
        )
        self.score_label.setObjectName("cardScoreLabel")
        self.score_label.setStyleSheet(
            "background-color: #EFF6FF; color: #1D4ED8; font-weight: 600; "
            "border-radius: 4px; padding: 2px 8px;"
        )
        header_row.addWidget(self.score_label, 0, Qt.AlignmentFlag.AlignTop)
        root.addLayout(header_row)

        # Metadata & Cost/Days badges row
        badges_row = QHBoxLayout()
        badges_row.setSpacing(8)

        self.authority_badge = QLabel(
            f"{result.doc.authority} · {result.doc.channel}",
            self,
        )
        self.authority_badge.setObjectName("cardAuthorityBadge")
        self.authority_badge.setStyleSheet(
            "background-color: #F1F5F9; color: #334155; border-radius: 4px; padding: 2px 8px;"
        )
        badges_row.addWidget(self.authority_badge)

        fee_display = (
            "مجاناً / Free (0 EGP)"
            if result.doc.fee_egp == 0
            else f"{result.doc.fee_egp:g} EGP"
        )
        self.cost_badge = QLabel(fee_display, self)
        self.cost_badge.setObjectName("cardCostBadge")
        self.cost_badge.setStyleSheet(
            "background-color: #ECFDF5; color: #047857; font-weight: 600; "
            "border-radius: 4px; padding: 2px 8px;"
        )
        badges_row.addWidget(self.cost_badge)

        self.days_badge = QLabel(
            f"{result.doc.processing_days} days / يوم",
            self,
        )
        self.days_badge.setObjectName("cardDaysBadge")
        self.days_badge.setStyleSheet(
            "background-color: #FEF3C7; color: #B45309; font-weight: 600; "
            "border-radius: 4px; padding: 2px 8px;"
        )
        badges_row.addWidget(self.days_badge)

        badges_row.addStretch(1)
        root.addLayout(badges_row)

        # Readiness progress bar row
        readiness_row = QHBoxLayout()
        readiness_row.setSpacing(8)

        total_reqs = len(result.doc.required_doc_ids)
        owned_count = len(result.owned_doc_ids)
        pct = int(round(max(0.0, min(1.0, result.readiness_score)) * 100))

        self.readiness_caption = QLabel(
            f"Readiness / الجاهزية: {pct}% ({owned_count}/{total_reqs} docs)",
            self,
        )
        self.readiness_caption.setObjectName("cardReadinessLabel")
        self.readiness_caption.setStyleSheet("color: #475569; font-size: 11px;")
        readiness_row.addWidget(self.readiness_caption)

        self.readiness_bar = QProgressBar(self)
        self.readiness_bar.setObjectName("cardReadinessBar")
        self.readiness_bar.setRange(0, 100)
        self.readiness_bar.setValue(pct)
        self.readiness_bar.setTextVisible(True)
        self.readiness_bar.setFormat("%p%")
        self.readiness_bar.setFixedHeight(16)
        readiness_row.addWidget(self.readiness_bar, 1)
        root.addLayout(readiness_row)

        # Highlighted snippet (computed via engine.build_snippet + engine.highlight_spans)
        terms = list(result.matched_terms)
        snippet_text = result.snippet or build_snippet(result.doc, terms, width=140)
        spans = highlight_spans(snippet_text, terms)
        self.snippet_text = snippet_text
        self.snippet_label = QLabel(self)
        self.snippet_label.setObjectName("cardSnippetLabel")
        self.snippet_label.setTextFormat(Qt.TextFormat.RichText)
        self.snippet_label.setWordWrap(True)
        self.snippet_label.setText(_render_highlighted_html(snippet_text, spans))
        self.snippet_label.setStyleSheet("color: #1E293B; font-size: 12px;")
        root.addWidget(self.snippet_label)

        # Footer actions: Rocchio feedback buttons + Prerequisite chain trigger
        actions_row = QHBoxLayout()
        actions_row.setSpacing(8)

        self.relevant_btn = QPushButton("👍 Relevant / مفيد", self)
        self.relevant_btn.setObjectName("cardRelevantBtn")
        self.relevant_btn.setCheckable(True)
        self.relevant_btn.setChecked(feedback_state is True)

        self.non_relevant_btn = QPushButton("👎 Not Relevant / غير مفيد", self)
        self.non_relevant_btn.setObjectName("cardNonRelevantBtn")
        self.non_relevant_btn.setCheckable(True)
        self.non_relevant_btn.setChecked(feedback_state is False)

        self.relevant_btn.clicked.connect(self._on_relevant_clicked)
        self.non_relevant_btn.clicked.connect(self._on_non_relevant_clicked)

        actions_row.addWidget(self.relevant_btn)
        actions_row.addWidget(self.non_relevant_btn)
        actions_row.addStretch(1)

        self.prereq_btn = QPushButton("المتطلبات / View Prerequisites", self)
        self.prereq_btn.setObjectName("cardPrereqBtn")
        self.prereq_btn.clicked.connect(
            lambda: self.prerequisites_clicked.emit(self.result.doc)
        )
        actions_row.addWidget(self.prereq_btn)
        root.addLayout(actions_row)

    def _on_relevant_clicked(self, checked: bool) -> None:
        if checked:
            self.non_relevant_btn.setChecked(False)
            self.feedback_toggled.emit(self.doc_id, True)
        else:
            self.feedback_toggled.emit(self.doc_id, None)

    def _on_non_relevant_clicked(self, checked: bool) -> None:
        if checked:
            self.relevant_btn.setChecked(False)
            self.feedback_toggled.emit(self.doc_id, False)
        else:
            self.feedback_toggled.emit(self.doc_id, None)


class SearchView(QWidget):
    """Interactive search workspace with autocomplete, filters, cards, and Rocchio."""

    procedure_selected = Signal(object)
    results_updated = Signal(list)
    search_failed = Signal(str)
    rocchio_applied = Signal(dict)

    def __init__(
        self,
        index: InvertedIndexProtocol | None = None,
        docs_by_id: dict[str, ProcedureDoc] | None = None,
        taxonomy: dict[str, DocTaxonomyItem] | None = None,
        trie: Any | None = None,
        owned_doc_ids: set[str] | frozenset[str] | None = None,
        docs: list[ProcedureDoc] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("searchView")

        self.index: InvertedIndexProtocol | None = index
        self.docs_by_id: dict[str, ProcedureDoc] = {}
        if docs_by_id:
            self.docs_by_id = dict(docs_by_id)
        elif docs:
            self.docs_by_id = {doc.doc_id: doc for doc in docs}

        self.taxonomy: dict[str, DocTaxonomyItem] = dict(taxonomy) if taxonomy else {}
        self.trie: Any | None = trie
        self.owned_doc_ids: set[str] = set(owned_doc_ids) if owned_doc_ids else set()

        self._thread_pool = QThreadPool.globalInstance()
        self._worker_signals = _WorkerSignals(self)
        self._worker_signals.search_finished.connect(self._on_search_finished)
        self._worker_signals.rocchio_finished.connect(self._on_rocchio_finished)
        self._worker_signals.failed.connect(self._on_worker_failed)

        self._request_seq: int = 0
        self._last_dispatched_id: int = 0
        self._last_handled_id: int = 0
        self._last_query: str = ""
        self.suggested_query: str | None = None
        self._unfiltered_results: list[SearchResult] = []
        self.current_results: list[SearchResult] = []
        self.cards: list[ProcedureCard] = []
        self._feedback_map: dict[str, bool] = {}  # doc_id -> True (rel) | False (non-rel)
        self._rocchio_deltas: dict[str, tuple[float, float]] = {}

        self._build_ui()
        self._ensure_trie()
        self._populate_filter_options()

    # ------------------------------------------------------------------ #
    # UI Construction
    # ------------------------------------------------------------------ #
    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        # 1. Search bar row + autocomplete
        search_row = QHBoxLayout()
        search_row.setSpacing(8)

        self.query_input = QLineEdit(self)
        self.query_input.setObjectName("searchQueryInput")
        self.query_input.setPlaceholderText(
            "ابحث بالعربية أو الإنجليزية أو الفرانكو (مثال: تجنيد، passport، tagneed)..."
        )
        self.query_input.returnPressed.connect(self.trigger_search)
        self.query_input.textChanged.connect(self._on_query_text_changed)

        self.completer_model = QStringListModel([], self)
        self.completer = QCompleter(self.completer_model, self)
        self.completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self.completer.setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
        self.query_input.setCompleter(self.completer)
        search_row.addWidget(self.query_input, 1)

        self.model_combo = QComboBox(self)
        self.model_combo.setObjectName("searchModelCombo")
        self.model_combo.addItem("BM25", "bm25")
        self.model_combo.addItem("TF-IDF", "tfidf")
        self.model_combo.addItem("Boolean", "boolean")
        self.model_combo.currentIndexChanged.connect(self._on_model_or_weight_changed)
        search_row.addWidget(self.model_combo)

        self.search_button = QPushButton("بحث / Search", self)
        self.search_button.setObjectName("searchSubmitButton")
        self.search_button.clicked.connect(lambda: self.trigger_search())
        search_row.addWidget(self.search_button)

        layout.addLayout(search_row)

        # 2. Metadata filters & retrieval parameters bar
        filters_row = QHBoxLayout()
        filters_row.setSpacing(8)

        filters_row.addWidget(QLabel("Authority / الجهة:", self))
        self.authority_combo = QComboBox(self)
        self.authority_combo.setObjectName("authorityFilterCombo")
        self.authority_combo.addItem("All Authorities / كل الجهات", "")
        self.authority_combo.currentIndexChanged.connect(self._on_filters_changed)
        filters_row.addWidget(self.authority_combo)

        filters_row.addWidget(QLabel("Channel / القناة:", self))
        self.channel_combo = QComboBox(self)
        self.channel_combo.setObjectName("channelFilterCombo")
        self.channel_combo.addItem("All Channels / كل القنوات", "")
        self.channel_combo.currentIndexChanged.connect(self._on_filters_changed)
        filters_row.addWidget(self.channel_combo)

        filters_row.addWidget(QLabel("Max Days / أقصى مدة:", self))
        self.max_days_spin = QSpinBox(self)
        self.max_days_spin.setObjectName("maxDaysFilterSpin")
        self.max_days_spin.setRange(0, 365)
        self.max_days_spin.setValue(0)
        self.max_days_spin.setSpecialValueText("Any / الكل")
        self.max_days_spin.setSuffix(" d")
        self.max_days_spin.valueChanged.connect(self._on_filters_changed)
        filters_row.addWidget(self.max_days_spin)

        filters_row.addWidget(QLabel("Wallet β:", self))
        self.beta_spin = QDoubleSpinBox(self)
        self.beta_spin.setObjectName("walletBetaSpin")
        self.beta_spin.setRange(0.0, 1.0)
        self.beta_spin.setSingleStep(0.05)
        self.beta_spin.setValue(0.30)
        self.beta_spin.valueChanged.connect(self._on_model_or_weight_changed)
        filters_row.addWidget(self.beta_spin)

        self.stemmer_checkbox = QCheckBox("Stemming / التجذير", self)
        self.stemmer_checkbox.setObjectName("stemmerCheckBox")
        self.stemmer_checkbox.setChecked(True)
        self.stemmer_checkbox.toggled.connect(self._on_model_or_weight_changed)
        filters_row.addWidget(self.stemmer_checkbox)

        self.clear_filters_button = QPushButton("Reset Filters", self)
        self.clear_filters_button.setObjectName("clearFiltersButton")
        self.clear_filters_button.clicked.connect(self.reset_filters)
        filters_row.addWidget(self.clear_filters_button)

        filters_row.addStretch(1)
        layout.addLayout(filters_row)

        # 3. "Did you mean...?" banner (hidden unless typo suggestion is found)
        self.did_you_mean_banner = QFrame(self)
        self.did_you_mean_banner.setObjectName("didYouMeanBanner")
        self.did_you_mean_banner.setStyleSheet(
            "QFrame#didYouMeanBanner {"
            "  background-color: #FFFBEB;"
            "  border: 1px solid #F59E0B;"
            "  border-radius: 6px;"
            "  padding: 4px 8px;"
            "}"
        )
        dym_layout = QHBoxLayout(self.did_you_mean_banner)
        dym_layout.setContentsMargins(8, 4, 8, 4)
        self.did_you_mean_button = QPushButton("", self.did_you_mean_banner)
        self.did_you_mean_button.setObjectName("didYouMeanButton")
        self.did_you_mean_button.setFlat(True)
        self.did_you_mean_button.setStyleSheet(
            "color: #B45309; font-weight: 700; text-align: left;"
        )
        self.did_you_mean_button.clicked.connect(self._apply_did_you_mean)
        dym_layout.addWidget(self.did_you_mean_button)
        dym_layout.addStretch(1)
        self.did_you_mean_banner.setVisible(False)
        layout.addWidget(self.did_you_mean_banner)

        # 4. Status + Rocchio Relevance Feedback bar
        status_row = QHBoxLayout()
        status_row.setSpacing(8)

        self.status_label = QLabel("Ready / جاهز للبحث", self)
        self.status_label.setObjectName("searchStatusLabel")
        self.status_label.setStyleSheet("color: #475569; font-size: 12px;")
        status_row.addWidget(self.status_label, 1)

        self.refine_button = QPushButton("Refine Results (Rocchio) / تحسين النتائج", self)
        self.refine_button.setObjectName("rocchioRefineButton")
        self.refine_button.setEnabled(False)
        self.refine_button.clicked.connect(self.trigger_rocchio_refinement)
        status_row.addWidget(self.refine_button)

        self.reset_feedback_button = QPushButton("Clear Feedback", self)
        self.reset_feedback_button.setObjectName("rocchioResetButton")
        self.reset_feedback_button.setEnabled(False)
        self.reset_feedback_button.clicked.connect(self.reset_feedback)
        status_row.addWidget(self.reset_feedback_button)

        layout.addLayout(status_row)

        # 5. Scrollable ranked cards container
        self.scroll_area = QScrollArea(self)
        self.scroll_area.setObjectName("resultsScrollArea")
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QFrame.Shape.NoFrame)

        self.cards_container = QWidget(self.scroll_area)
        self.cards_container.setObjectName("cardsContainer")
        self.cards_container.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
        )
        self.results_layout = QVBoxLayout(self.cards_container)
        self.results_layout.setContentsMargins(0, 0, 0, 0)
        self.results_layout.setSpacing(10)
        self.results_layout.addStretch(1)

        self.scroll_area.setWidget(self.cards_container)
        layout.addWidget(self.scroll_area, 1)

    # ------------------------------------------------------------------ #
    # Context Setters (called by main.py and tests)
    # ------------------------------------------------------------------ #
    def set_context(
        self,
        *,
        index: InvertedIndexProtocol | None = None,
        docs_by_id: dict[str, ProcedureDoc] | None = None,
        docs: list[ProcedureDoc] | None = None,
        taxonomy: dict[str, DocTaxonomyItem] | None = None,
        trie: Any | None = None,
        owned_doc_ids: Iterable[str] | None = None,
    ) -> None:
        """Update corpus, index, trie, and wallet state in one call."""
        if index is not None:
            self.index = index
        if docs_by_id is not None:
            self.docs_by_id = dict(docs_by_id)
        elif docs is not None:
            self.docs_by_id = {doc.doc_id: doc for doc in docs}
        if taxonomy is not None:
            self.taxonomy = dict(taxonomy)
        if trie is not None:
            self.trie = trie
        if owned_doc_ids is not None:
            self.owned_doc_ids = {str(item) for item in owned_doc_ids}

        self._ensure_trie()
        self._populate_filter_options()

    def set_index(self, index: InvertedIndexProtocol) -> None:
        self.index = index
        self._ensure_trie()

    def set_docs(
        self, docs: dict[str, ProcedureDoc] | list[ProcedureDoc]
    ) -> None:
        if isinstance(docs, dict):
            self.docs_by_id = dict(docs)
        else:
            self.docs_by_id = {doc.doc_id: doc for doc in docs}
        self._ensure_trie()
        self._populate_filter_options()

    def set_taxonomy(self, taxonomy: dict[str, DocTaxonomyItem]) -> None:
        self.taxonomy = dict(taxonomy)
        self._ensure_trie()

    def set_trie(self, trie: Any) -> None:
        self.trie = trie

    def on_wallet_changed(self, owned_doc_ids: Iterable[str]) -> None:
        """Synchronize wallet ownership and re-rank active query if present."""
        self.owned_doc_ids = {str(item) for item in owned_doc_ids}
        if self._last_query:
            self.trigger_search(self._last_query)

    set_owned_doc_ids = on_wallet_changed
    update_wallet = on_wallet_changed

    def _ensure_trie(self) -> None:
        """Build PrefixTrie via ``core.preprocessing.build_trie`` when inputs exist."""
        if (
            self.trie is None
            and self.index is not None
            and self.docs_by_id
            and callable(_build_trie)
        ):
            self.trie = _build_trie(
                self.index,
                list(self.docs_by_id.values()),
                self.taxonomy,
            )

    def _populate_filter_options(self) -> None:
        """Populate Authority and Channel dropdowns from loaded ProcedureDocs."""
        current_auth = self.authority_combo.currentData()
        current_chan = self.channel_combo.currentData()

        authorities = sorted(
            {doc.authority for doc in self.docs_by_id.values() if doc.authority}
        )
        channels = sorted(
            {doc.channel for doc in self.docs_by_id.values() if doc.channel}
        )

        self.authority_combo.blockSignals(True)
        self.authority_combo.clear()
        self.authority_combo.addItem("All Authorities / كل الجهات", "")
        for auth in authorities:
            self.authority_combo.addItem(auth, auth)
        if current_auth in authorities:
            self.authority_combo.setCurrentIndex(
                self.authority_combo.findData(current_auth)
            )
        self.authority_combo.blockSignals(False)

        self.channel_combo.blockSignals(True)
        self.channel_combo.clear()
        self.channel_combo.addItem("All Channels / كل القنوات", "")
        for chan in channels:
            self.channel_combo.addItem(chan, chan)
        if current_chan in channels:
            self.channel_combo.setCurrentIndex(
                self.channel_combo.findData(current_chan)
            )
        self.channel_combo.blockSignals(False)

    # ------------------------------------------------------------------ #
    # Filter Helpers
    # ------------------------------------------------------------------ #
    def current_filters(self) -> SearchFilters:
        """Build a frozen ``SearchFilters`` object from the current UI controls."""
        auth = self.authority_combo.currentData()
        chan = self.channel_combo.currentData()
        days_val = self.max_days_spin.value()

        authorities = frozenset({str(auth)}) if auth else frozenset()
        channels = frozenset({str(chan)}) if chan else frozenset()
        max_days = int(days_val) if days_val > 0 else None

        return SearchFilters(
            authorities=authorities,
            channels=channels,
            max_days=max_days,
        )

    def reset_filters(self) -> None:
        """Reset all metadata filter controls to unconstrained defaults."""
        self.authority_combo.setCurrentIndex(0)
        self.channel_combo.setCurrentIndex(0)
        self.max_days_spin.setValue(0)

    def _on_filters_changed(self) -> None:
        """Re-apply ``engine.filter_results`` immediately when filters change."""
        if not self._unfiltered_results:
            return
        filtered = filter_results(self._unfiltered_results, self.current_filters())
        self._render_results(filtered)

    # ------------------------------------------------------------------ #
    # Autocomplete & "Did You Mean...?"
    # ------------------------------------------------------------------ #
    def _on_query_text_changed(self, text: str) -> None:
        """Query PrefixTrie for Arabic/English/Franco autocomplete suggestions."""
        if self.trie is None or not text or text[-1].isspace():
            self.completer_model.setStringList([])
            return

        stripped = text.strip()
        last_token = stripped.rsplit(maxsplit=1)[-1]
        suggestions = list(self.trie.autocomplete(last_token, limit=8))
        if len(stripped.split()) > 1:
            for item in self.trie.autocomplete(stripped, limit=8):
                if item not in suggestions and len(suggestions) < 8:
                    suggestions.append(item)

        self.completer_model.setStringList(suggestions)
        if suggestions and self.query_input.hasFocus():
            self.completer.complete()

    def _update_did_you_mean(self, query: str, results: list[SearchResult]) -> None:
        """Show typo suggestion banner via ``core.preprocessing.suggest_correction``."""
        suggest_fn = getattr(_preprocessing, "suggest_correction", _suggest_correction)
        if not query.strip() or self.index is None or not callable(suggest_fn):
            self.suggested_query = None
            self.did_you_mean_banner.setVisible(False)
            return

        vocab = self.index.vocabulary()
        if not vocab:
            self.suggested_query = None
            self.did_you_mean_banner.setVisible(False)
            return

        matched_vocab_terms = {
            term for res in results for term in res.matched_terms
        }

        raw_tokens = query.strip().split()
        corrected_tokens: list[str] = []
        changed = False
        for tok in raw_tokens:
            low = tok.lower()
            if tok in vocab or low in vocab:
                corrected_tokens.append(tok)
                continue
            suggestion = suggest_fn(tok, vocab, max_distance=2)
            if suggestion and suggestion != tok:
                if not results or (
                    suggestion in matched_vocab_terms
                    and not low.startswith(suggestion.lower())
                ):
                    corrected_tokens.append(suggestion)
                    changed = True
                    continue
            corrected_tokens.append(tok)

        if changed:
            candidate = " ".join(corrected_tokens)
            self.suggested_query = candidate
            self.did_you_mean_button.setText(
                f"هل تقصد: {candidate}؟   |   Did you mean: {candidate}?"
            )
            self.did_you_mean_banner.setVisible(True)
        else:
            self.suggested_query = None
            self.did_you_mean_banner.setVisible(False)

    def _apply_did_you_mean(self) -> None:
        """Accept the suggested query correction and trigger a new search."""
        if not self.suggested_query:
            return
        corrected = self.suggested_query
        self.did_you_mean_banner.setVisible(False)
        self.query_input.setText(corrected)
        self.trigger_search(corrected)

    # ------------------------------------------------------------------ #
    # Search & Rocchio Worker Dispatch
    # ------------------------------------------------------------------ #
    def _on_model_or_weight_changed(self) -> None:
        if self._last_query:
            self.trigger_search(self._last_query)

    def trigger_search(self, query: str | None = None) -> None:
        """Dispatch ``engine.run_query`` asynchronously on ``QThreadPool``."""
        if query is not None and not isinstance(query, bool):
            active_query = query
        else:
            active_query = self.query_input.text()

        cleaned = active_query.strip()
        self._request_seq += 1
        request_id = self._request_seq

        if not cleaned or self.index is None:
            self._last_query = cleaned
            self._unfiltered_results = []
            self.suggested_query = None
            self.did_you_mean_banner.setVisible(False)
            self._render_results([])
            self.status_label.setText("Enter a query to search / أدخل عبارة للبحث")
            return

        if cleaned != self._last_query:
            self._feedback_map.clear()
            self._rocchio_deltas.clear()
            self._sync_feedback_buttons()

        self._last_query = cleaned
        self._last_dispatched_id = request_id
        model_data = self.model_combo.currentData()
        model: Literal["boolean", "tfidf", "bm25"] = (
            model_data if model_data in ("boolean", "tfidf", "bm25") else "bm25"
        )

        self.status_label.setText("Searching... / جاري البحث...")
        worker = _SearchWorker(
            request_id=request_id,
            query=cleaned,
            index=self.index,
            docs_by_id=self.docs_by_id,
            model=model,
            owned_doc_ids=self.owned_doc_ids,
            beta=float(self.beta_spin.value()),
            use_stemmer=self.stemmer_checkbox.isChecked(),
            limit=50,
            signals=self._worker_signals,
        )
        self._thread_pool.start(worker)

    def trigger_rocchio_refinement(self) -> None:
        """Dispatch ``engine.refine_with_feedback`` asynchronously on ``QThreadPool``."""
        if not self._last_query or self.index is None or not self._feedback_map:
            return

        relevant_ids = [
            doc_id for doc_id, is_rel in self._feedback_map.items() if is_rel is True
        ]
        non_relevant_ids = [
            doc_id for doc_id, is_rel in self._feedback_map.items() if is_rel is False
        ]
        if not relevant_ids and not non_relevant_ids:
            return

        self._request_seq += 1
        request_id = self._request_seq
        self._last_dispatched_id = request_id
        self.status_label.setText(
            "Refining with Rocchio feedback... / جاري تحسين النتائج..."
        )

        worker = _RocchioWorker(
            request_id=request_id,
            query=self._last_query,
            index=self.index,
            docs_by_id=self.docs_by_id,
            relevant_doc_ids=relevant_ids,
            non_relevant_doc_ids=non_relevant_ids,
            use_stemmer=self.stemmer_checkbox.isChecked(),
            limit=50,
            signals=self._worker_signals,
        )
        self._thread_pool.start(worker)

    def wait_for_workers(self, timeout_ms: int = 3000) -> bool:
        """Block until background QThreadPool tasks finish and deliver queued signals."""
        done = self._thread_pool.waitForDone(timeout_ms)
        app = QApplication.instance()
        if app is not None:
            deadline = QDeadlineTimer(timeout_ms)
            QCoreApplication.sendPostedEvents()
            app.processEvents()
            while (
                self._last_handled_id < self._last_dispatched_id
                and not deadline.hasExpired()
            ):
                QCoreApplication.sendPostedEvents()
                app.processEvents()
        return done and (self._last_handled_id >= self._last_dispatched_id)

    def _on_search_finished(
        self,
        request_id: int,
        query: str,
        results: list[SearchResult],
    ) -> None:
        self._last_handled_id = max(self._last_handled_id, request_id)
        if request_id != self._request_seq:
            return
        self._unfiltered_results = list(results)
        self._update_did_you_mean(query, self._unfiltered_results)
        filtered = filter_results(self._unfiltered_results, self.current_filters())
        self._render_results(filtered)

    def _on_rocchio_finished(
        self,
        request_id: int,
        query: str,
        results: list[SearchResult],
        deltas: dict[str, tuple[float, float]],
    ) -> None:
        self._last_handled_id = max(self._last_handled_id, request_id)
        if request_id != self._request_seq:
            return
        self._rocchio_deltas = dict(deltas)
        self._unfiltered_results = list(results)
        self.did_you_mean_banner.setVisible(False)
        filtered = filter_results(self._unfiltered_results, self.current_filters())
        self._render_results(filtered)
        self.status_label.setText(
            f"Rocchio refined: {len(filtered)} result(s) "
            f"({len(self._rocchio_deltas)} expanded term weights)"
        )
        self.rocchio_applied.emit(dict(self._rocchio_deltas))

    def _on_worker_failed(self, request_id: int, error_message: str) -> None:
        self._last_handled_id = max(self._last_handled_id, request_id)
        if request_id != self._request_seq:
            return
        self.status_label.setText(f"Search error: {error_message}")
        self.search_failed.emit(error_message)

    # ------------------------------------------------------------------ #
    # Feedback & Card Rendering
    # ------------------------------------------------------------------ #
    def _on_card_feedback_toggled(
        self, doc_id: str, state: bool | None
    ) -> None:
        if state is None:
            self._feedback_map.pop(doc_id, None)
        else:
            self._feedback_map[doc_id] = state
        self._sync_feedback_buttons()

    def _sync_feedback_buttons(self) -> None:
        has_feedback = bool(self._feedback_map)
        self.refine_button.setEnabled(has_feedback)
        self.reset_feedback_button.setEnabled(has_feedback)

    def reset_feedback(self) -> None:
        """Clear relevance feedback selections and restore original search results."""
        self._feedback_map.clear()
        self._rocchio_deltas.clear()
        self._sync_feedback_buttons()
        if self._last_query:
            self.trigger_search(self._last_query)

    def rendered_doc_ids(self) -> list[str]:
        """Return the ordered list of ``doc_id``s currently rendered as cards."""
        return [card.doc_id for card in self.cards]

    def _render_results(self, results: list[SearchResult]) -> None:
        self.current_results = list(results)

        for card in self.cards:
            self.results_layout.removeWidget(card)
            card.deleteLater()
        self.cards.clear()

        for res in self.current_results:
            card = ProcedureCard(
                res,
                feedback_state=self._feedback_map.get(res.doc.doc_id),
                parent=self.cards_container,
            )
            card.feedback_toggled.connect(self._on_card_feedback_toggled)
            card.prerequisites_clicked.connect(self.procedure_selected.emit)
            # Insert above the trailing stretch item
            insert_pos = max(0, self.results_layout.count() - 1)
            self.results_layout.insertWidget(insert_pos, card)
            self.cards.append(card)

        total_unfiltered = len(self._unfiltered_results)
        shown = len(self.current_results)
        if total_unfiltered == shown:
            self.status_label.setText(f"{shown} result(s) / {shown} نتيجة")
        else:
            self.status_label.setText(
                f"Showing {shown} of {total_unfiltered} result(s) (filtered)"
            )
        self.results_updated.emit(list(self.current_results))