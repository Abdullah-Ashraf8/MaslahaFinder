"""Smart Search workspace with autocomplete, ranked ProcedureCards, filters, and Rocchio feedback.

Strictly UI-only: zero tokenization, normalization, stemming, or scoring logic.
All retrieval, snippet extraction, highlighting, trie autocomplete, and typo
suggestions are delegated to ``retrieval.engine`` and ``core.preprocessing``.
"""

from __future__ import annotations

import html
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QStringListModel, Qt, QTimer, Signal
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import (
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

from core.models import DocTaxonomyItem, InvertedIndexProtocol, ProcedureDoc, SearchResult
from core.autocomplete import PrefixTrie, build_trie
from retrieval.engine import (
    SearchFilters,
    build_snippet,
    filter_results,
    highlight_spans,
    refine_with_feedback,
    run_query,
    split_channel,
    suggest_query_correction,
)

__all__ = [
    "ProcedureCard",
    "SearchView",
]

_MODE_LABELS: dict[str, tuple[str, str]] = {
    "In-Person": ("حضوري", "In-Person"),
    "Online": ("إلكتروني", "Online"),
    "Hybrid": ("مختلط", "Hybrid"),
}

# Provider/portal components (ar, en).  Arabic wording should be reviewed by a native
# reviewer before release.
_PROVIDER_LABELS: dict[str, tuple[str, str]] = {
    "Digital Egypt": ("مصر الرقمية", "Digital Egypt"),
    "Citizen Service Office": ("مكتب خدمة المواطنين", "Citizen Service Office"),
    "EEHC Portal": ("بوابة الشركة القابضة للكهرباء", "EEHC Portal"),
    "ETA Portal": ("بوابة مصلحة الضرائب", "ETA Portal"),
    "Bank Portal": ("بوابة البنك", "Bank Portal"),
    "Consular Portal": ("البوابة القنصلية", "Consular Portal"),
    "Gas Company Portal": ("بوابة شركة الغاز", "Gas Company Portal"),
    "MOI Portal": ("بوابة وزارة الداخلية", "MOI Portal"),
    "MOSS Portal": ("بوابة وزارة التضامن الاجتماعي", "MOSS Portal"),
    "NOSI Portal": ("بوابة هيئة التأمين الاجتماعي", "NOSI Portal"),
    "Syndicate Portal": ("بوابة النقابة", "Syndicate Portal"),
    "Tagneed Portal": ("بوابة التجنيد", "Tagneed Portal"),
    "University Portal": ("بوابة الجامعة", "University Portal"),
    "MSMEDA Portal": ("بوابة جهاز تنمية المشروعات", "MSMEDA Portal"),
    "SCU Portal": ("بوابة المجلس الأعلى للجامعات", "SCU Portal"),
}


def _channel_component_label(part: str, lang: str) -> str:
    pair = _MODE_LABELS.get(part) or _PROVIDER_LABELS.get(part)
    if pair is None:
        return part
    return pair[0] if lang == "ar" else pair[1]


def _canonical_channel(channel: str) -> str:
    """Canonical order: mode first (In-Person/Online/Hybrid), then providers sorted."""
    parts = sorted(split_channel(channel))
    modes = [p for p in parts if p in _MODE_LABELS]
    others = [p for p in parts if p not in _MODE_LABELS]
    return " / ".join([*modes, *others])


def _format_channel(channel: str, lang: str) -> str:
    parts = [p for p in (x.strip() for x in channel.split("/")) if p]
    if not parts:
        return channel
    return " / ".join(_channel_component_label(p, lang) for p in parts)


_SEARCH_STRINGS: dict[str, dict[str, str]] = {
    "ar": {
        "search_placeholder": "ابحث عن إجراء حكومي أو جامعي بالعربية أو الإنجليزية أو الفرانكو (مثال: تجنيد، فيش وتشبيه، tagneed)...",
        "search_btn": "بحث",
        "model_label": "نموذج الاسترجاع:",
        "model_bm25": "BM25",
        "model_tfidf": "TF-IDF",
        "model_boolean": "Boolean",
        "authority_label": "الجهة المختصة:",
        "all_authorities": "جميع الجهات الحكومية والجامعية",
        "channel_label": "قناة التقديم:",
        "all_channels": "جميع قنوات التقديم",
        "max_days_label": "الحد الأقصى للأيام:",
        "any_days": "بدون حد",
        "days_suffix": " يوم",
        "wallet_weight_label": "تأثير المحفظة (β):",
        "refine_btn": "تحسين النتائج بالتغذية الراجعة (Rocchio)",
        "clear_feedback_btn": "مسح التحديد",
        "did_you_mean": "هل تقصد: {suggestion} ؟",
        "error_title": "تعذّر تنفيذ البحث",
        "retry": "إعادة المحاولة",
        "clear_query": "مسح الاستعلام",
        "dismiss": "إغلاق",
        "searching": "جارٍ البحث…",
        "syntax_hint": "تحقق من صياغة الاستعلام المنطقي (الأقواس والمعاملات AND / OR / NOT).",
        "results_count": "تم العثور على {count} إجراء مطابق",
        "empty_state": "ابدأ بكتابة اسم الإجراء أو المستند المطلوب في شريط البحث أعلاه.",
        "no_results": "لا توجد إجراءات مطابقة للبحث أو عوامل التصفية الحالية.",
        "feedback_hint": "حدّد الإجراءات الملائمة أو غير الملائمة ثم اضغط على «تحسين النتائج» لإعادة ترتيب الاستعلام.",
    },
    "en": {
        "search_placeholder": "Search government or university procedures in Arabic, English, or Franco (e.g., passport, tagneed, فيش)...",
        "search_btn": "Search",
        "model_label": "Retrieval Model:",
        "model_bm25": "BM25",
        "model_tfidf": "TF-IDF",
        "model_boolean": "Boolean",
        "authority_label": "Authority:",
        "all_authorities": "All Authorities",
        "channel_label": "Channel:",
        "all_channels": "All Channels",
        "max_days_label": "Max Days:",
        "any_days": "No limit",
        "days_suffix": " days",
        "wallet_weight_label": "Wallet Weight (β):",
        "refine_btn": "Refine Results (Rocchio Feedback)",
        "clear_feedback_btn": "Clear Feedback",
        "did_you_mean": "Did you mean: {suggestion}?",
        "error_title": "Search failed",
        "retry": "Retry",
        "clear_query": "Clear query",
        "dismiss": "Dismiss",
        "searching": "Searching…",
        "syntax_hint": "Check the Boolean syntax (parentheses and AND / OR / NOT operators).",
        "results_count": "Found {count} matching procedure(s)",
        "empty_state": "Type a procedure or document name in the search bar above to begin.",
        "no_results": "No procedures matched the current query or filter criteria.",
        "feedback_hint": "Mark cards as Relevant or Not Relevant, then click Refine Results to re-rank.",
    },
}

_CARD_STRINGS: dict[str, dict[str, str]] = {
    "ar": {
        "free": "مجاني (0 ج.م)",
        "fee": "{fee:.0f} ج.م",
        "same_day": "فوري (0 يوم)",
        "days": "{days} يوم عمل",
        "score": "درجة التطابق: {score:.3f}",
        "readiness": "جاهزية المستندات: {pct}% ({owned}/{total})",
        "no_docs_req": "جاهزية المستندات: 100% (لا يتطلب مستندات مسبقة)",
        "missing_prefix": "ينقصك: ",
        "relevant": "ملائم",
        "not_relevant": "غير ملائم",
        "details_btn": "عرض المتطلبات والخطوات",
    },
    "en": {
        "free": "Free (0 EGP)",
        "fee": "{fee:.0f} EGP",
        "same_day": "Same day (0 d)",
        "days": "{days} business days",
        "score": "Score: {score:.3f}",
        "readiness": "Document Readiness: {pct}% ({owned}/{total})",
        "no_docs_req": "Document Readiness: 100% (No prerequisites required)",
        "missing_prefix": "Missing: ",
        "relevant": "Relevant",
        "not_relevant": "Not Relevant",
        "details_btn": "Prerequisites and Steps",
    },
}


def _render_highlighted_html(snippet: str, spans: list[tuple[int, int]]) -> str:
    """Convert plain snippet text + highlight spans into escaped rich HTML."""
    if not snippet:
        return ""
    if not spans:
        return html.escape(snippet)

    ordered = sorted(
        [(max(0, s), min(len(snippet), e)) for s, e in spans if e > s],
        key=lambda item: item[0],
    )
    parts: list[str] = []
    cursor = 0
    for start, end in ordered:
        if start < cursor:
            start = cursor
        if start >= end:
            continue
        if start > cursor:
            parts.append(html.escape(snippet[cursor:start]))
        highlighted = html.escape(snippet[start:end])
        parts.append(
            '<span style="background-color:#FEF08A; color:#0B1F3A; '
            'font-weight:700; padding:0 3px; border-radius:3px;">'
            f"{highlighted}</span>"
        )
        cursor = end
    if cursor < len(snippet):
        parts.append(html.escape(snippet[cursor:]))
    return "".join(parts)


class ProcedureCard(QFrame):
    """Elevated result card with readiness accent bar, metadata pills, and feedback toggles."""

    clicked = Signal(object)
    feedback_toggled = Signal(str, str, bool)

    def __init__(
        self,
        result: SearchResult,
        *,
        taxonomy: dict[str, DocTaxonomyItem] | None = None,
        query_terms: list[str] | None = None,
        lang: str = "ar",
        is_relevant: bool = False,
        is_non_relevant: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("procedure_card")
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        self.result = result
        self.taxonomy = taxonomy or {}
        self.query_terms = list(query_terms or result.matched_terms)
        self._lang = "en" if str(lang).lower().startswith("en") else "ar"

        self._build_ui()
        self.relevant_btn.setChecked(is_relevant)
        self.non_relevant_btn.setChecked(is_non_relevant)
        self.retranslate_ui(self._lang)

    def _build_ui(self) -> None:
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Colored Readiness Accent Bar (right edge in RTL, left edge in LTR)
        self.accent_bar = QFrame(self)
        self.accent_bar.setObjectName("card_accent_bar")
        self.accent_bar.setFixedWidth(6)
        self._apply_accent_color()
        outer.addWidget(self.accent_bar)

        body = QVBoxLayout()
        body.setContentsMargins(16, 12, 16, 12)
        body.setSpacing(8)

        # Row 1: Primary Title + Score Pill
        header_row = QHBoxLayout()
        header_row.setSpacing(10)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)

        self.primary_title_label = QLabel(self)
        self.primary_title_label.setObjectName("card_primary_title")
        self.primary_title_label.setWordWrap(True)
        self.primary_title_label.setStyleSheet(
            "font-size: 15px; font-weight: 700; color: #0B1F3A; background: transparent;"
        )
        title_col.addWidget(self.primary_title_label)

        self.secondary_title_label = QLabel(self)
        self.secondary_title_label.setObjectName("card_secondary_title")
        self.secondary_title_label.setWordWrap(True)
        self.secondary_title_label.setStyleSheet(
            "font-size: 12px; font-weight: 500; color: #64748B; background: transparent;"
        )
        title_col.addWidget(self.secondary_title_label)

        header_row.addLayout(title_col, stretch=1)

        self.score_badge = QLabel(self)
        self.score_badge.setObjectName("score_badge")
        self.score_badge.setStyleSheet(
            "background-color: #EFF6FF; color: #1E3A8A; border: 1px solid #BFDBFE; "
            "border-radius: 6px; padding: 3px 9px; font-size: 11px; font-weight: 700;"
        )
        header_row.addWidget(self.score_badge, alignment=Qt.AlignmentFlag.AlignTop)

        body.addLayout(header_row)

        # Row 2: Structured Metadata Pills (Authority, Channel, Fee in EGP, Days)
        pills_row = QHBoxLayout()
        pills_row.setSpacing(8)

        pill_base_style = (
            "background-color: #F1F5F9; color: #334155; border: 1px solid #CBD5E1; "
            "border-radius: 6px; padding: 3px 9px; font-size: 12px; font-weight: 600;"
        )

        self.authority_badge = QLabel(self)
        self.authority_badge.setObjectName("authority_badge")
        self.authority_badge.setStyleSheet(pill_base_style)
        pills_row.addWidget(self.authority_badge)

        self.channel_badge = QLabel(self)
        self.channel_badge.setObjectName("channel_badge")
        self.channel_badge.setStyleSheet(pill_base_style)
        pills_row.addWidget(self.channel_badge)

        self.fee_badge = QLabel(self)
        self.fee_badge.setObjectName("fee_badge")
        self.fee_badge.setStyleSheet(
            "background-color: #ECFDF5; color: #065F46; border: 1px solid #A7F3D0; "
            "border-radius: 6px; padding: 3px 9px; font-size: 12px; font-weight: 700;"
        )
        pills_row.addWidget(self.fee_badge)

        self.days_badge = QLabel(self)
        self.days_badge.setObjectName("days_badge")
        self.days_badge.setStyleSheet(
            "background-color: #FEF3C7; color: #92400E; border: 1px solid #FDE68A; "
            "border-radius: 6px; padding: 3px 9px; font-size: 12px; font-weight: 700;"
        )
        pills_row.addWidget(self.days_badge)

        pills_row.addStretch(1)
        body.addLayout(pills_row)

        # Row 3: Highlighted Snippet
        self.snippet_label = QLabel(self)
        self.snippet_label.setObjectName("snippet_label")
        self.snippet_label.setWordWrap(True)
        self.snippet_label.setTextFormat(Qt.TextFormat.RichText)
        self.snippet_label.setStyleSheet(
            "color: #334155; font-size: 12px; background: transparent; padding: 2px 0;"
        )
        body.addWidget(self.snippet_label)

        # Row 4: Document Readiness Bar + Missing Docs Hint + Action & Rocchio Pills
        footer_row = QHBoxLayout()
        footer_row.setSpacing(10)

        readiness_col = QVBoxLayout()
        readiness_col.setSpacing(3)

        self.readiness_label = QLabel(self)
        self.readiness_label.setObjectName("readiness_label")
        self.readiness_label.setStyleSheet(
            "font-size: 12px; font-weight: 700; color: #0F172A; background: transparent;"
        )
        readiness_col.addWidget(self.readiness_label)

        self.readiness_bar = QProgressBar(self)
        self.readiness_bar.setObjectName("readiness_bar")
        self.readiness_bar.setRange(0, 100)
        pct = int(round(max(0.0, min(1.0, self.result.readiness_score)) * 100))
        self.readiness_bar.setValue(pct)
        self.readiness_bar.setFixedHeight(9)
        self.readiness_bar.setTextVisible(False)
        chunk_color = "#059669" if pct >= 100 else "#0D9488"
        self.readiness_bar.setStyleSheet(
            f"QProgressBar {{ background-color: #E2E8F0; border-radius: 4px; }}"
            f"QProgressBar::chunk {{ background-color: {chunk_color}; border-radius: 4px; }}"
        )
        readiness_col.addWidget(self.readiness_bar)

        self.missing_docs_label = QLabel(self)
        self.missing_docs_label.setObjectName("missing_docs_label")
        self.missing_docs_label.setWordWrap(True)
        self.missing_docs_label.setStyleSheet(
            "font-size: 11px; color: #B45309; background: transparent;"
        )
        readiness_col.addWidget(self.missing_docs_label)

        footer_row.addLayout(readiness_col, stretch=1)

        self.details_button = QPushButton(self)
        self.details_button.setObjectName("secondary_btn")
        self.details_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.details_button.clicked.connect(self._emit_clicked)
        footer_row.addWidget(self.details_button, alignment=Qt.AlignmentFlag.AlignBottom)

        self.relevant_btn = QPushButton(self)
        self.relevant_btn.setObjectName("relevant_pill")
        self.relevant_btn.setCheckable(True)
        self.relevant_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.relevant_btn.toggled.connect(self._on_relevant_toggled)
        footer_row.addWidget(self.relevant_btn, alignment=Qt.AlignmentFlag.AlignBottom)

        self.non_relevant_btn = QPushButton(self)
        self.non_relevant_btn.setObjectName("non_relevant_pill")
        self.non_relevant_btn.setCheckable(True)
        self.non_relevant_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.non_relevant_btn.toggled.connect(self._on_non_relevant_toggled)
        footer_row.addWidget(self.non_relevant_btn, alignment=Qt.AlignmentFlag.AlignBottom)

        body.addLayout(footer_row)
        outer.addLayout(body, stretch=1)

    def _apply_accent_color(self) -> None:
        r = self.result.readiness_score
        if r >= 0.9999:
            color = "#059669"
        elif r > 0.0:
            color = "#0D9488"
        else:
            color = "#94A3B8"
        self.accent_bar.setStyleSheet(
            f"background-color: {color}; border-top-left-radius: 9px; border-bottom-left-radius: 9px;"
        )

    def _emit_clicked(self) -> None:
        self.clicked.emit(self.result.doc)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self.result.doc)
        super().mouseReleaseEvent(event)

    def _on_relevant_toggled(self, checked: bool) -> None:
        if checked and self.non_relevant_btn.isChecked():
            self.non_relevant_btn.blockSignals(True)
            self.non_relevant_btn.setChecked(False)
            self.non_relevant_btn.blockSignals(False)
        self.feedback_toggled.emit(self.result.doc.doc_id, "relevant", checked)

    def _on_non_relevant_toggled(self, checked: bool) -> None:
        if checked and self.relevant_btn.isChecked():
            self.relevant_btn.blockSignals(True)
            self.relevant_btn.setChecked(False)
            self.relevant_btn.blockSignals(False)
        self.feedback_toggled.emit(self.result.doc.doc_id, "non_relevant", checked)

    def retranslate_ui(self, lang: str) -> None:
        """Render clean single-language primary/secondary titles, badges, and pills."""
        self._lang = "en" if str(lang).lower().startswith("en") else "ar"
        strings = _CARD_STRINGS[self._lang]
        doc = self.result.doc

        if self._lang == "ar":
            self.primary_title_label.setText(doc.title_ar)
            self.secondary_title_label.setText(doc.title_en)
        else:
            self.primary_title_label.setText(doc.title_en)
            self.secondary_title_label.setText(doc.title_ar)

        display_score = (
            self.result.final_score
            if self.result.final_score > 0.0
            else self.result.ir_score
        )
        self.score_badge.setText(strings["score"].format(score=display_score))
        authority_text = (
            (doc.authority_en or doc.authority) if self._lang == "en" else doc.authority
        )
        self.authority_badge.setText(authority_text)
        self.channel_badge.setText(_format_channel(doc.channel, self._lang))

        if doc.fee_egp <= 0.0:
            self.fee_badge.setText(strings["free"])
        else:
            self.fee_badge.setText(strings["fee"].format(fee=doc.fee_egp))

        if doc.processing_days <= 0:
            self.days_badge.setText(strings["same_day"])
        else:
            self.days_badge.setText(strings["days"].format(days=doc.processing_days))

        snippet_text = self.result.snippet or build_snippet(doc, self.query_terms)
        spans = highlight_spans(snippet_text, self.query_terms)
        self.snippet_label.setText(_render_highlighted_html(snippet_text, spans))

        total_req = len(doc.required_doc_ids)
        owned_cnt = len(self.result.owned_doc_ids)
        pct = int(round(max(0.0, min(1.0, self.result.readiness_score)) * 100))
        if total_req == 0:
            self.readiness_label.setText(strings["no_docs_req"])
        else:
            self.readiness_label.setText(
                strings["readiness"].format(pct=pct, owned=owned_cnt, total=total_req)
            )

        if self.result.missing_doc_ids:
            missing_names: list[str] = []
            for m_id in self.result.missing_doc_ids:
                item = self.taxonomy.get(m_id)
                if item is not None:
                    missing_names.append(item.name_ar if self._lang == "ar" else item.name_en)
                else:
                    missing_names.append(m_id)
            self.missing_docs_label.setText(
                strings["missing_prefix"] + " • ".join(missing_names)
            )
            self.missing_docs_label.show()
        else:
            self.missing_docs_label.hide()

        self.details_button.setText(strings["details_btn"])
        self.relevant_btn.setText(strings["relevant"])
        self.non_relevant_btn.setText(strings["not_relevant"])


class SearchView(QWidget):
    """Bilingual IR search workspace delegating all retrieval to ``retrieval.engine``."""

    procedure_selected = Signal(object)
    search_completed = Signal(str, str, list, object, float)
    rocchio_completed = Signal(str, list, dict, list, list)

    def __init__(
        self,
        index: InvertedIndexProtocol,
        docs: list[ProcedureDoc] | dict[str, ProcedureDoc],
        taxonomy: dict[str, DocTaxonomyItem] | None = None,
        *,
        trie: PrefixTrie | None = None,
        owned_doc_ids: set[str] | list[str] | None = None,
        runner: Callable[..., Any] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("SearchView")

        self.index = index
        if isinstance(docs, dict):
            self.docs_by_id: dict[str, ProcedureDoc] = dict(docs)
            self.docs: list[ProcedureDoc] = list(docs.values())
        else:
            self.docs = list(docs)
            self.docs_by_id = {d.doc_id: d for d in self.docs}

        self.taxonomy: dict[str, DocTaxonomyItem] = dict(taxonomy or {})
        self.trie: PrefixTrie = trie or build_trie(self.index, self.docs, self.taxonomy)
        self.owned_doc_ids: set[str] = set(owned_doc_ids or ())
        self._runner = runner
        self._lang: str = "ar"
        self._authority_en_map: dict[str, str] = {}

        self._unfiltered_results: list[SearchResult] = []
        self.current_results: list[SearchResult] = []
        self.cards: list[ProcedureCard] = []
        self._relevant_ids: set[str] = set()
        self._non_relevant_ids: set[str] = set()
        self._last_query: str = ""
        self._last_suggestion: str = ""
        self._request_id: int = 0
        self._busy: bool = False
        self._last_error_query: str = ""
        self._beta_timer = QTimer(self)
        self._beta_timer.setSingleShot(True)
        self._beta_timer.setInterval(300)
        self._beta_timer.timeout.connect(self._fire_beta_search)

        self._build_ui()
        self._populate_filter_options()
        self.retranslate_ui("ar")

    # ------------------------------------------------------------------ #
    # UI Construction
    # ------------------------------------------------------------------ #
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(10)

        # Controls Card
        controls_card = QFrame(self)
        controls_card.setObjectName("search_controls_card")
        controls_layout = QVBoxLayout(controls_card)
        controls_layout.setContentsMargins(14, 12, 14, 12)
        controls_layout.setSpacing(10)

        # Row 1: Query LineEdit + Autocomplete + Search Button
        query_row = QHBoxLayout()
        query_row.setSpacing(10)

        self.query_input = QLineEdit(controls_card)
        self.query_input.setObjectName("query_input")
        self.query_input.setClearButtonEnabled(True)
        self.query_input.setMinimumHeight(38)
        self.query_input.setStyleSheet("font-size: 14px; padding: 6px 12px;")
        self.query_input.textEdited.connect(self._on_text_edited)
        self.query_input.returnPressed.connect(self.trigger_search)
        self.query_input.textChanged.connect(self._sync_search_enabled)

        self._completer_model = QStringListModel(self)
        self._completer = QCompleter(self._completer_model, self.query_input)
        self._completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self._completer.setFilterMode(Qt.MatchFlag.MatchContains)
        self._completer.setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
        self.query_input.setCompleter(self._completer)

        query_row.addWidget(self.query_input, stretch=1)

        self.search_button = QPushButton(controls_card)
        self.search_button.setObjectName("primary_btn")
        self.search_button.setMinimumHeight(38)
        self.search_button.setMinimumWidth(110)
        self.search_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.search_button.clicked.connect(self.trigger_search)
        self.search_button.setEnabled(False)
        query_row.addWidget(self.search_button)

        controls_layout.addLayout(query_row)

        # Row 2: Retrieval Model + Authority + Channel + Max Days + Wallet Beta
        filters_row = QHBoxLayout()
        filters_row.setSpacing(10)

        self.model_label = QLabel(controls_card)
        self.model_label.setStyleSheet("font-weight: 700; color: #334155;")
        filters_row.addWidget(self.model_label)

        self.model_combo = QComboBox(controls_card)
        self.model_combo.setObjectName("model_combo")
        self.model_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.model_combo.setMinimumContentsLength(18)
        self.model_combo.setSizePolicy(
            QSizePolicy.Policy.MinimumExpanding, QSizePolicy.Policy.Fixed
        )
        self.model_combo.currentIndexChanged.connect(self._on_model_changed)
        filters_row.addWidget(self.model_combo)

        self.authority_label = QLabel(controls_card)
        self.authority_label.setStyleSheet("font-weight: 700; color: #334155;")
        filters_row.addWidget(self.authority_label)

        self.authority_combo = QComboBox(controls_card)
        self.authority_combo.setObjectName("authority_combo")
        self.authority_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.authority_combo.setMinimumContentsLength(22)
        self.authority_combo.setSizePolicy(
            QSizePolicy.Policy.MinimumExpanding, QSizePolicy.Policy.Fixed
        )
        self.authority_combo.currentIndexChanged.connect(self._on_filter_changed)
        filters_row.addWidget(self.authority_combo)

        self.channel_label = QLabel(controls_card)
        self.channel_label.setStyleSheet("font-weight: 700; color: #334155;")
        filters_row.addWidget(self.channel_label)

        self.channel_combo = QComboBox(controls_card)
        self.channel_combo.setObjectName("channel_combo")
        self.channel_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.channel_combo.setMinimumContentsLength(16)
        self.channel_combo.setSizePolicy(
            QSizePolicy.Policy.MinimumExpanding, QSizePolicy.Policy.Fixed
        )
        self.channel_combo.currentIndexChanged.connect(self._on_filter_changed)
        filters_row.addWidget(self.channel_combo)

        self.max_days_label = QLabel(controls_card)
        self.max_days_label.setStyleSheet("font-weight: 700; color: #334155;")
        filters_row.addWidget(self.max_days_label)

        self.max_days_spin = QSpinBox(controls_card)
        self.max_days_spin.setObjectName("max_days_spin")
        self.max_days_spin.setRange(0, 365)
        self.max_days_spin.setValue(0)
        self.max_days_spin.setMinimumWidth(95)
        self.max_days_spin.valueChanged.connect(self._on_filter_changed)
        filters_row.addWidget(self.max_days_spin)

        controls_layout.addLayout(filters_row)

        # Row 3: Wallet Readiness Weight Slider + Rocchio Refinement Controls
        action_row = QHBoxLayout()
        action_row.setSpacing(10)

        self.wallet_weight_label = QLabel(controls_card)
        self.wallet_weight_label.setStyleSheet("font-weight: 700; color: #334155;")
        action_row.addWidget(self.wallet_weight_label)

        self.wallet_weight_slider = QSlider(Qt.Orientation.Horizontal, controls_card)
        self.wallet_weight_slider.setObjectName("wallet_weight_slider")
        self.wallet_weight_slider.setRange(0, 100)
        self.wallet_weight_slider.setValue(35)
        self.wallet_weight_slider.setFixedWidth(130)
        self.wallet_weight_slider.valueChanged.connect(self._on_beta_changed)
        action_row.addWidget(self.wallet_weight_slider)

        self.beta_value_label = QLabel("0.35", controls_card)
        self.beta_value_label.setObjectName("beta_value_label")
        self.beta_value_label.setStyleSheet(
            "font-weight: 700; color: #0F766E; min-width: 34px;"
        )
        action_row.addWidget(self.beta_value_label)

        action_row.addStretch(1)

        self.feedback_hint_label = QLabel(controls_card)
        self.feedback_hint_label.setStyleSheet("font-size: 12px; color: #64748B;")
        self.feedback_hint_label.setWordWrap(True)
        self.feedback_hint_label.setMinimumWidth(120)
        action_row.addWidget(self.feedback_hint_label)

        self.clear_feedback_button = QPushButton(controls_card)
        self.clear_feedback_button.setObjectName("secondary_btn")
        self.clear_feedback_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.clear_feedback_button.setEnabled(False)
        self.clear_feedback_button.clicked.connect(self._clear_feedback)
        action_row.addWidget(self.clear_feedback_button)

        self.refine_button = QPushButton(controls_card)
        self.refine_button.setObjectName("primary_btn")
        self.refine_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.refine_button.setEnabled(False)
        self.refine_button.clicked.connect(self.trigger_rocchio_refinement)
        action_row.addWidget(self.refine_button)

        controls_layout.addLayout(action_row)
        root.addWidget(controls_card)

        # "Did you mean...?" Banner
        self.did_you_mean_banner = QFrame(self)
        self.did_you_mean_banner.setObjectName("did_you_mean_banner")
        dym_layout = QHBoxLayout(self.did_you_mean_banner)
        dym_layout.setContentsMargins(14, 8, 14, 8)
        dym_layout.setSpacing(10)

        self.did_you_mean_button = QPushButton(self.did_you_mean_banner)
        self.did_you_mean_button.setObjectName("did_you_mean_button")
        self.did_you_mean_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.did_you_mean_button.setStyleSheet(
            "background: transparent; border: none; color: #92400E; "
            "font-size: 13px; font-weight: 700; text-align: left;"
        )
        self.did_you_mean_button.clicked.connect(self._accept_suggestion)
        dym_layout.addWidget(self.did_you_mean_button)
        dym_layout.addStretch(1)

        self.did_you_mean_banner.hide()
        root.addWidget(self.did_you_mean_banner)

        # Search error banner (visible, dismissible, with Retry / Clear query)
        self.error_banner = QFrame(self)
        self.error_banner.setObjectName("search_error_banner")
        self.error_banner.setStyleSheet(
            "QFrame#search_error_banner { background: #FEF2F2; border: 1px solid #FCA5A5; "
            "border-radius: 8px; } QFrame#search_error_banner QLabel { color: #991B1B; }"
        )
        err_layout = QHBoxLayout(self.error_banner)
        err_layout.setContentsMargins(14, 8, 14, 8)
        err_layout.setSpacing(10)
        self.error_label = QLabel(self.error_banner)
        self.error_label.setObjectName("search_error_label")
        self.error_label.setWordWrap(True)
        err_layout.addWidget(self.error_label, stretch=1)
        self.error_retry_button = QPushButton(self.error_banner)
        self.error_retry_button.setObjectName("secondary_btn")
        self.error_retry_button.clicked.connect(self._retry_after_error)
        err_layout.addWidget(self.error_retry_button)
        self.error_clear_button = QPushButton(self.error_banner)
        self.error_clear_button.setObjectName("secondary_btn")
        self.error_clear_button.clicked.connect(self._clear_query_after_error)
        err_layout.addWidget(self.error_clear_button)
        self.error_dismiss_button = QPushButton(self.error_banner)
        self.error_dismiss_button.setObjectName("secondary_btn")
        self.error_dismiss_button.clicked.connect(self.error_banner.hide)
        err_layout.addWidget(self.error_dismiss_button)
        self.error_banner.hide()
        root.addWidget(self.error_banner)

        # Results Count Bar
        self.results_status_label = QLabel(self)
        self.results_status_label.setObjectName("results_status_label")
        self.results_status_label.setStyleSheet(
            "font-size: 13px; font-weight: 700; color: #475569; padding: 0 4px;"
        )
        root.addWidget(self.results_status_label)

        # Scrollable Ranked ProcedureCards List
        self.scroll_area = QScrollArea(self)
        self.scroll_area.setObjectName("results_scroll_area")
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        self.results_container = QWidget(self.scroll_area)
        self.results_container.setObjectName("results_container")
        self.cards_layout = QVBoxLayout(self.results_container)
        self.cards_layout.setContentsMargins(2, 2, 2, 12)
        self.cards_layout.setSpacing(10)

        self.empty_state_label = QLabel(self.results_container)
        self.empty_state_label.setObjectName("empty_state_label")
        self.empty_state_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_state_label.setWordWrap(True)
        self.empty_state_label.setStyleSheet(
            "color: #64748B; font-size: 14px; font-weight: 600; padding: 48px 24px;"
        )
        self.cards_layout.addWidget(self.empty_state_label)
        self.cards_layout.addStretch(1)

        self.scroll_area.setWidget(self.results_container)
        root.addWidget(self.scroll_area, stretch=1)

    def _populate_filter_options(self) -> None:
        self._authority_en_map = {}
        for d in self.docs:
            auth_ar = d.authority.strip()
            auth_en = (d.authority_en or "").strip()
            if auth_ar and auth_en and auth_ar not in self._authority_en_map:
                self._authority_en_map[auth_ar] = auth_en

        authorities = sorted({d.authority.strip() for d in self.docs if d.authority.strip()})
        # Canonical channel options: every individual component plus every canonical
        # compound (mode first), deduplicated regardless of stored order.
        channel_set: set[str] = set()
        for d in self.docs:
            if not d.channel.strip():
                continue
            channel_set.add(_canonical_channel(d.channel))
            for part in split_channel(d.channel):
                channel_set.add(part)
        channels = sorted(channel_set, key=lambda c: (c.count("/"), c))

        self.authority_combo.blockSignals(True)
        self.authority_combo.clear()
        self.authority_combo.addItem("", userData="")
        for auth in authorities:
            self.authority_combo.addItem(auth, userData=auth)
        self.authority_combo.blockSignals(False)

        self.channel_combo.blockSignals(True)
        self.channel_combo.clear()
        self.channel_combo.addItem("", userData="")
        for ch in channels:
            self.channel_combo.addItem(ch, userData=ch)
        self.channel_combo.blockSignals(False)

    # ------------------------------------------------------------------ #
    # Bilingual Retranslation
    # ------------------------------------------------------------------ #
    def retranslate_ui(self, lang: str) -> None:
        """Update all labels, placeholders, combos, and cards cleanly in ``lang``."""
        self._lang = "en" if str(lang).lower().startswith("en") else "ar"
        strings = _SEARCH_STRINGS[self._lang]

        self.query_input.setPlaceholderText(strings["search_placeholder"])
        self.search_button.setText(strings["search_btn"])
        self.model_label.setText(strings["model_label"])
        self.authority_label.setText(strings["authority_label"])
        self.channel_label.setText(strings["channel_label"])
        self.max_days_label.setText(strings["max_days_label"])
        self.max_days_spin.setSpecialValueText(strings["any_days"])
        self.max_days_spin.setSuffix(strings["days_suffix"])
        self.wallet_weight_label.setText(strings["wallet_weight_label"])
        self.feedback_hint_label.setText(strings["feedback_hint"])
        self.feedback_hint_label.setToolTip(strings["feedback_hint"])
        self.clear_feedback_button.setText(strings["clear_feedback_btn"])
        self.refine_button.setText(strings["refine_btn"])
        self.error_retry_button.setText(strings["retry"])
        self.error_clear_button.setText(strings["clear_query"])
        self.error_dismiss_button.setText(strings["dismiss"])

        # Update Model Combo items without losing selection
        current_model = self.selected_model()
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        self.model_combo.addItem(strings["model_bm25"], userData="bm25")
        self.model_combo.addItem(strings["model_tfidf"], userData="tfidf")
        self.model_combo.addItem(strings["model_boolean"], userData="boolean")
        for _i, _tip in enumerate(
            (
                "BM25 – field-weighted probabilistic ranking" if self._lang == "en" else "BM25 – الترتيب الاحتمالي الموزون",
                "TF-IDF – vector cosine similarity" if self._lang == "en" else "TF-IDF – تشابه جيب التمام",
                "Boolean – exact logical operators" if self._lang == "en" else "Boolean – البحث المنطقي الدقيق",
            )
        ):
            self.model_combo.setItemData(_i, _tip, Qt.ItemDataRole.ToolTipRole)
        idx = self.model_combo.findData(current_model)
        self.model_combo.setCurrentIndex(max(0, idx))
        self.model_combo.blockSignals(False)

        # Update Authority "All" label and per-authority display text (preserving canonical userData)
        self.authority_combo.blockSignals(True)
        if self.authority_combo.count() > 0:
            self.authority_combo.setItemText(0, strings["all_authorities"])
            for i in range(1, self.authority_combo.count()):
                raw_auth = str(self.authority_combo.itemData(i) or "")
                display_auth = (
                    self._authority_en_map.get(raw_auth, raw_auth)
                    if self._lang == "en"
                    else raw_auth
                )
                self.authority_combo.setItemText(i, display_auth)
        self.authority_combo.blockSignals(False)

        # Update Channel labels
        self.channel_combo.blockSignals(True)
        if self.channel_combo.count() > 0:
            self.channel_combo.setItemText(0, strings["all_channels"])
            for i in range(1, self.channel_combo.count()):
                raw_ch = str(self.channel_combo.itemData(i) or "")
                self.channel_combo.setItemText(i, _format_channel(raw_ch, self._lang))
        self.channel_combo.blockSignals(False)

        if self._last_suggestion:
            self.did_you_mean_button.setText(
                strings["did_you_mean"].format(suggestion=self._last_suggestion)
            )

        if self.cards:
            self.results_status_label.setText(
                strings["results_count"].format(count=len(self.current_results))
            )
            for card in self.cards:
                card.retranslate_ui(self._lang)
        elif self._last_query:
            self.results_status_label.setText(strings["results_count"].format(count=0))
            self.empty_state_label.setText(strings["no_results"])
        else:
            self.results_status_label.setText("")
            self.empty_state_label.setText(strings["empty_state"])

    # ------------------------------------------------------------------ #
    # Query, Filter & Wallet Accessors
    # ------------------------------------------------------------------ #
    def selected_model(self) -> str:
        data = self.model_combo.currentData()
        return str(data) if data else "bm25"

    def current_beta(self) -> float:
        return round(self.wallet_weight_slider.value() / 100.0, 2)

    def current_filters(self) -> SearchFilters:
        auth = str(self.authority_combo.currentData() or "").strip()
        ch = str(self.channel_combo.currentData() or "").strip()
        days = self.max_days_spin.value()
        return SearchFilters(
            authorities=frozenset({auth}) if auth else frozenset(),
            channels=frozenset({ch}) if ch else frozenset(),
            max_days=days if days > 0 else None,
        )

    def set_owned_doc_ids(self, owned_doc_ids: set[str] | list[str]) -> None:
        """Update wallet document IDs and refresh readiness scores on active search."""
        self.owned_doc_ids = set(owned_doc_ids)
        if self._last_query.strip():
            self.trigger_search()

    # ------------------------------------------------------------------ #
    # Autocomplete & Spelling Correction
    # ------------------------------------------------------------------ #
    def _on_text_edited(self, text: str) -> None:
        cleaned = text.strip()
        if not cleaned:
            self._completer_model.setStringList([])
            return
        last_word = cleaned.split()[-1]
        suggestions = self.trie.autocomplete(last_word, limit=8)
        if len(cleaned.split()) > 1:
            prefix = " ".join(cleaned.split()[:-1])
            suggestions = [f"{prefix} {s}" for s in suggestions]
        self._completer_model.setStringList(suggestions)

    def _update_did_you_mean(self, query: str) -> None:
        """Show a script-aware "Did you mean" banner (never for Boolean syntax)."""
        suggestion = ""
        if query.strip() and self.selected_model() != "boolean":
            corrected, _repl = suggest_query_correction(
                query, self.index, use_stemmer=self.index.use_stemmer
            )
            suggestion = corrected or ""
        if suggestion and suggestion.lower() != query.strip().lower():
            self._last_suggestion = suggestion
            self.did_you_mean_button.setText(
                _SEARCH_STRINGS[self._lang]["did_you_mean"].format(suggestion=suggestion)
            )
            self.did_you_mean_banner.show()
        else:
            self._last_suggestion = ""
            self.did_you_mean_banner.hide()

    def _accept_suggestion(self) -> None:
        if self._last_suggestion:
            self.query_input.setText(self._last_suggestion)
            self.did_you_mean_banner.hide()
            self.trigger_search()

    # ------------------------------------------------------------------ #
    # Search & Rocchio Execution
    # ------------------------------------------------------------------ #
    def _sync_search_enabled(self, text: str = "") -> None:
        self.search_button.setEnabled(bool(self.query_input.text().strip()) and not self._busy)

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        self._sync_search_enabled()
        if busy:
            self.results_status_label.setText(_SEARCH_STRINGS[self._lang]["searching"])

    def _show_error(self, exc: BaseException | str) -> None:
        strings = _SEARCH_STRINGS[self._lang]
        msg = str(exc).strip().splitlines()[-1] if str(exc).strip() else exc.__class__.__name__
        if self.selected_model() == "boolean":
            msg = f"{msg}\n{strings['syntax_hint']}"
        self.error_label.setText(f"{strings['error_title']}: {msg}")
        self.error_banner.show()

    def _on_search_error(self, request_id: int, exc: BaseException | str) -> None:
        if request_id != self._request_id:
            return
        self._set_busy(False)
        # Stale results are cleared so the UI never claims success for a failed query.
        self._unfiltered_results = []
        self._render_results([])
        self.results_status_label.setText("")
        self.did_you_mean_banner.hide()
        self._last_error_query = self._last_query
        self._show_error(exc)

    def _retry_after_error(self) -> None:
        self.error_banner.hide()
        self.trigger_search()

    def _clear_query_after_error(self) -> None:
        self.error_banner.hide()
        self.query_input.clear()
        self.trigger_search()

    def _dispatch(self, work: Callable[[], Any], done: Callable[[Any], None], request_id: int) -> None:
        def _guarded_done(payload: Any) -> None:
            if request_id != self._request_id:
                return  # superseded or cleared while running
            self._set_busy(False)
            done(payload)

        def _guarded_error(exc: BaseException | str) -> None:
            self._on_search_error(request_id, exc)

        if callable(self._runner):
            self._set_busy(True)
            try:
                self._runner(work, on_result=_guarded_done, on_error=_guarded_error)
            except TypeError:
                self._runner(work, on_result=_guarded_done)
        else:
            try:
                payload = work()
            except Exception as exc:  # noqa: BLE001 - surfaced in the UI
                self._on_search_error(request_id, exc)
                return
            _guarded_done(payload)

    def trigger_search(self, query: str | None = None) -> None:
        """Execute search via ``retrieval.engine.run_query`` (async if runner provided)."""
        if isinstance(query, str):
            self.query_input.setText(query)

        self._beta_timer.stop()
        self._request_id += 1
        request_id = self._request_id
        self.error_banner.hide()

        q_text = self.query_input.text().strip()
        self._last_query = q_text
        if not q_text:
            self._set_busy(False)
            self._unfiltered_results = []
            self._render_results([])
            self.did_you_mean_banner.hide()
            self._last_suggestion = ""
            return

        model = self.selected_model()
        beta = self.current_beta()
        owned = set(self.owned_doc_ids)
        filters = self.current_filters()

        def _work() -> list[SearchResult]:
            # Fetch unfiltered results so changing UI filters is instantaneous
            return run_query(
                q_text,
                self.index,
                self.docs_by_id,
                model=model,  # type: ignore[arg-type]
                owned_doc_ids=owned,
                beta=beta,
                filters=None,
                use_stemmer=self.index.use_stemmer,
            )

        def _done(raw_results: list[SearchResult]) -> None:
            if self.query_input.text().strip() != q_text:
                return  # field edited since this request was issued
            self._unfiltered_results = list(raw_results)
            filtered = filter_results(self._unfiltered_results, filters)
            self._render_results(filtered)
            # Offer a correction whenever one applies, even if results were returned.
            self._update_did_you_mean(q_text)
            self.search_completed.emit(q_text, model, filtered, filters, beta)

        self._dispatch(_work, _done, request_id)

    def trigger_rocchio_refinement(self) -> None:
        """Re-rank results via ``retrieval.engine.refine_with_feedback``."""
        q_text = self.query_input.text().strip() or self._last_query
        if not q_text or (not self._relevant_ids and not self._non_relevant_ids):
            return

        self._request_id += 1
        request_id = self._request_id
        self.error_banner.hide()
        rel_ids = sorted(self._relevant_ids)
        non_rel_ids = sorted(self._non_relevant_ids)
        filters = self.current_filters()

        def _work() -> tuple[list[SearchResult], dict[str, tuple[float, float]]]:
            return refine_with_feedback(
                q_text,
                self.index,
                self.docs_by_id,
                rel_ids,
                non_rel_ids,
                use_stemmer=self.index.use_stemmer,
            )

        def _done(payload: tuple[list[SearchResult], dict[str, tuple[float, float]]]) -> None:
            refined_results, delta_map = payload
            self._unfiltered_results = list(refined_results)
            filtered = filter_results(self._unfiltered_results, filters)
            self._render_results(filtered)
            self.rocchio_completed.emit(q_text, filtered, delta_map, rel_ids, non_rel_ids)

        self._dispatch(_work, _done, request_id)

    def _on_model_changed(self) -> None:
        if self._last_query.strip():
            self.trigger_search()

    def _on_filter_changed(self) -> None:
        if self._unfiltered_results:
            filtered = filter_results(self._unfiltered_results, self.current_filters())
            self._render_results(filtered)
            self.search_completed.emit(
                self._last_query,
                self.selected_model(),
                filtered,
                self.current_filters(),
                self.current_beta(),
            )
        elif self._last_query.strip():
            self.trigger_search()

    def _on_beta_changed(self, value: int) -> None:
        self.beta_value_label.setText(f"{value / 100.0:.2f}")
        if self._last_query.strip():
            self._beta_timer.start()  # debounce: search once the slider settles

    def _fire_beta_search(self) -> None:
        if self._last_query.strip():
            self.trigger_search()

    def _on_card_feedback_toggled(self, doc_id: str, kind: str, checked: bool) -> None:
        if kind == "relevant":
            if checked:
                self._relevant_ids.add(doc_id)
                self._non_relevant_ids.discard(doc_id)
            else:
                self._relevant_ids.discard(doc_id)
        elif kind == "non_relevant":
            if checked:
                self._non_relevant_ids.add(doc_id)
                self._relevant_ids.discard(doc_id)
            else:
                self._non_relevant_ids.discard(doc_id)

        has_feedback = bool(self._relevant_ids or self._non_relevant_ids)
        self.refine_button.setEnabled(has_feedback)
        self.clear_feedback_button.setEnabled(has_feedback)

    def _clear_feedback(self) -> None:
        self._relevant_ids.clear()
        self._non_relevant_ids.clear()
        self.refine_button.setEnabled(False)
        self.clear_feedback_button.setEnabled(False)
        for card in self.cards:
            card.relevant_btn.blockSignals(True)
            card.non_relevant_btn.blockSignals(True)
            card.relevant_btn.setChecked(False)
            card.non_relevant_btn.setChecked(False)
            card.relevant_btn.blockSignals(False)
            card.non_relevant_btn.blockSignals(False)
        if self._last_query.strip():
            self.trigger_search()

    # ------------------------------------------------------------------ #
    # Rendering Cards
    # ------------------------------------------------------------------ #
    def _render_results(self, results: list[SearchResult]) -> None:
        self.current_results = list(results)
        strings = _SEARCH_STRINGS[self._lang]

        for card in self.cards:
            self.cards_layout.removeWidget(card)
            card.deleteLater()
        self.cards.clear()

        if not self.current_results:
            self.empty_state_label.setText(
                strings["no_results"] if self._last_query else strings["empty_state"]
            )
            self.empty_state_label.show()
            self.results_status_label.setText(
                strings["results_count"].format(count=0) if self._last_query else ""
            )
            return

        self.empty_state_label.hide()
        self.results_status_label.setText(
            strings["results_count"].format(count=len(self.current_results))
        )

        query_terms = [t for t in self._last_query.split() if t]
        insert_pos = 0
        for res in self.current_results:
            card = ProcedureCard(
                res,
                taxonomy=self.taxonomy,
                query_terms=query_terms,
                lang=self._lang,
                is_relevant=res.doc.doc_id in self._relevant_ids,
                is_non_relevant=res.doc.doc_id in self._non_relevant_ids,
                parent=self.results_container,
            )
            card.clicked.connect(self.procedure_selected.emit)
            card.feedback_toggled.connect(self._on_card_feedback_toggled)
            self.cards_layout.insertWidget(insert_pos, card)
            self.cards.append(card)
            insert_pos += 1