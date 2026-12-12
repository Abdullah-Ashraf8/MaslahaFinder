"""My Documents Wallet checklist view with live UTF-8 persistence and readiness tracking.

Strictly UI-only: persists owned document IDs via ``retrieval.wallet_ranker`` and
emits ``wallet_changed`` on every change.
"""

from __future__ import annotations

import inspect
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from core.models import DocTaxonomyItem
from core.paths import user_data_path
from retrieval.wallet_ranker import load_wallet, save_wallet

__all__ = ["WalletPanel"]

_WALLET_STRINGS: dict[str, dict[str, str]] = {
    "ar": {
        "title": "محفظة المستندات الشخصية",
        "subtitle": "حدّد المستندات والوثائق المتوفرة لديك حالياً لحساب نسبة جاهزيتك تلقائياً وتقليل خطوات الإجراءات.",
        "progress_fmt": "تمتلك {owned} من أصل {total} مستند ({pct}%)",
        "filter_placeholder": "تصفية المستندات بالاسم العربي أو الإنجليزي أو المسميات الشائعة...",
        "select_all": "تحديد الكل",
        "select_visible": "تحديد المعروض",
        "clear_all": "إلغاء تحديد الكل",
        "aliases_prefix": "مسميات شائعة: ",
    },
    "en": {
        "title": "My Documents Wallet",
        "subtitle": "Check the documents you already possess to automatically compute procedure readiness and skip completed steps.",
        "progress_fmt": "Owned {owned} of {total} documents ({pct}%)",
        "filter_placeholder": "Filter documents by Arabic name, English name, or aliases...",
        "select_all": "Select All",
        "select_visible": "Select Visible",
        "clear_all": "Clear All",
        "aliases_prefix": "Aliases: ",
    },
}


def _safe_save_wallet(owned_doc_ids: set[str], wallet_path: Path) -> None:
    """Persist wallet state regardless of parameter order without blocking UI signals."""
    try:
        wallet_path.parent.mkdir(parents=True, exist_ok=True)
        params = list(inspect.signature(save_wallet).parameters.keys())
        if params and params[0] in {"path", "wallet_path", "file_path"}:
            save_wallet(wallet_path, sorted(owned_doc_ids))  # type: ignore[arg-type]
        else:
            save_wallet(sorted(owned_doc_ids), wallet_path)  # type: ignore[arg-type]
    except Exception:
        pass


class _WalletRowWidget(QFrame):
    """Spacious two-line checklist row with primary title and secondary alias chips."""

    def __init__(self, item: DocTaxonomyItem, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.item = item
        self.setObjectName("wallet_item_row")
        self.setStyleSheet(
            "QFrame#wallet_item_row {"
            "  background-color: #FFFFFF;"
            "  border: 1px solid #CBD5E1;"
            "  border-radius: 8px;"
            "}"
            "QFrame#wallet_item_row:hover {"
            "  border-color: #0D9488;"
            "  background-color: #F8FAFC;"
            "}"
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(6)

        self.checkbox = QCheckBox(self)
        self.checkbox.setObjectName(f"wallet_check_{item.doc_id}")
        self.checkbox.setCursor(Qt.CursorShape.PointingHandCursor)
        self.checkbox.setStyleSheet(
            "QCheckBox { font-size: 14px; font-weight: 700; color: #0B1F3A; spacing: 10px; }"
            "QCheckBox::indicator { width: 18px; height: 18px; border-radius: 4px; "
            "  border: 1px solid #94A3B8; background-color: #FFFFFF; }"
            "QCheckBox::indicator:checked { background-color: #0F766E; border-color: #0F766E; }"
        )
        layout.addWidget(self.checkbox)

        # Line 2: Secondary language title + formatted alias chips
        meta_row = QHBoxLayout()
        meta_row.setContentsMargins(28, 0, 28, 0)
        meta_row.setSpacing(6)

        self.secondary_label = QLabel(self)
        self.secondary_label.setStyleSheet(
            "font-size: 12px; font-weight: 600; color: #475569; background: transparent;"
        )
        meta_row.addWidget(self.secondary_label)

        for alias in item.aliases[:5]:
            chip = QLabel(alias, self)
            chip.setStyleSheet(
                "background-color: #F1F5F9; color: #334155; border: 1px solid #CBD5E1; "
                "border-radius: 5px; padding: 1px 7px; font-size: 11px; font-weight: 600;"
            )
            meta_row.addWidget(chip)

        meta_row.addStretch(1)
        layout.addLayout(meta_row)

    def retranslate_ui(self, lang: str) -> None:
        if lang == "ar":
            self.checkbox.setText(self.item.name_ar)
            self.secondary_label.setText(self.item.name_en)
        else:
            self.checkbox.setText(self.item.name_en)
            self.secondary_label.setText(self.item.name_ar)


class WalletPanel(QWidget):
    """Interactive checklist of canonical documents persisted to ``wallet_state.json``."""

    wallet_changed = Signal(object)

    def __init__(
        self,
        taxonomy: dict[str, DocTaxonomyItem] | list[DocTaxonomyItem],
        owned_doc_ids: set[str] | list[str] | None = None,
        wallet_path: Path | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("WalletPanel")

        if isinstance(taxonomy, dict):
            self.taxonomy: dict[str, DocTaxonomyItem] = dict(taxonomy)
        else:
            self.taxonomy = {item.doc_id: item for item in taxonomy}

        self._wallet_path: Path = wallet_path or user_data_path("wallet_state.json")
        if owned_doc_ids is not None:
            self._owned_doc_ids: set[str] = set(owned_doc_ids)
        else:
            try:
                self._owned_doc_ids = set(load_wallet(self._wallet_path))
            except Exception:
                self._owned_doc_ids = set()

        self._lang: str = "ar"
        self.checkboxes: dict[str, QCheckBox] = {}
        self._rows: dict[str, _WalletRowWidget] = {}

        self._build_ui()
        self.retranslate_ui("ar")
        self._update_summary()

    # ------------------------------------------------------------------ #
    # UI Construction
    # ------------------------------------------------------------------ #
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(12)

        # Elevated Summary Card
        summary_card = QFrame(self)
        summary_card.setObjectName("wallet_summary_card")
        summary_layout = QVBoxLayout(summary_card)
        summary_layout.setContentsMargins(18, 14, 18, 14)
        summary_layout.setSpacing(10)

        top_row = QHBoxLayout()
        top_row.setSpacing(12)

        text_col = QVBoxLayout()
        text_col.setSpacing(3)

        self.title_label = QLabel(summary_card)
        self.title_label.setStyleSheet(
            "font-size: 17px; font-weight: 700; color: #0B1F3A; background: transparent;"
        )
        text_col.addWidget(self.title_label)

        self.subtitle_label = QLabel(summary_card)
        self.subtitle_label.setWordWrap(True)
        self.subtitle_label.setStyleSheet(
            "font-size: 12px; color: #475569; background: transparent;"
        )
        text_col.addWidget(self.subtitle_label)

        top_row.addLayout(text_col, stretch=1)

        self.select_all_btn = QPushButton(summary_card)
        self.select_all_btn.setObjectName("primary_btn")
        self.select_all_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.select_all_btn.clicked.connect(self.select_all)
        top_row.addWidget(self.select_all_btn)

        self.clear_all_btn = QPushButton(summary_card)
        self.clear_all_btn.setObjectName("secondary_btn")
        self.clear_all_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.clear_all_btn.clicked.connect(self.clear_all)
        top_row.addWidget(self.clear_all_btn)

        summary_layout.addLayout(top_row)

        # Owned Progress Label + Bar
        self.progress_label = QLabel(summary_card)
        self.progress_label.setObjectName("wallet_progress_label")
        self.progress_label.setStyleSheet(
            "font-size: 13px; font-weight: 700; color: #0F766E; background: transparent;"
        )
        summary_layout.addWidget(self.progress_label)

        self.owned_progress_bar = QProgressBar(summary_card)
        self.owned_progress_bar.setObjectName("wallet_progress_bar")
        self.owned_progress_bar.setRange(0, max(1, len(self.taxonomy)))
        self.owned_progress_bar.setFixedHeight(12)
        self.owned_progress_bar.setTextVisible(False)
        summary_layout.addWidget(self.owned_progress_bar)

        # Filter Box
        self.filter_input = QLineEdit(summary_card)
        self.filter_input.setObjectName("wallet_filter_input")
        self.filter_input.setClearButtonEnabled(True)
        self.filter_input.setMinimumHeight(34)
        self.filter_input.textChanged.connect(self._apply_filter)
        summary_layout.addWidget(self.filter_input)

        root.addWidget(summary_card)

        # Scrollable Checklist
        self.scroll_area = QScrollArea(self)
        self.scroll_area.setObjectName("wallet_scroll_area")
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        list_container = QWidget(self.scroll_area)
        list_container.setObjectName("wallet_list_container")
        self.list_layout = QVBoxLayout(list_container)
        self.list_layout.setContentsMargins(2, 2, 2, 12)
        self.list_layout.setSpacing(8)

        sorted_items = sorted(self.taxonomy.values(), key=lambda x: x.doc_id)
        for item in sorted_items:
            row = _WalletRowWidget(item, parent=list_container)
            row.checkbox.setChecked(item.doc_id in self._owned_doc_ids)
            row.checkbox.toggled.connect(
                lambda checked, did=item.doc_id: self._on_item_toggled(did, checked)
            )
            self.checkboxes[item.doc_id] = row.checkbox
            self._rows[item.doc_id] = row
            self.list_layout.addWidget(row)

        self.list_layout.addStretch(1)
        self.scroll_area.setWidget(list_container)
        root.addWidget(self.scroll_area, stretch=1)

    # ------------------------------------------------------------------ #
    # Bilingual Retranslation
    # ------------------------------------------------------------------ #
    def retranslate_ui(self, lang: str) -> None:
        """Update all WalletPanel headings, buttons, filter placeholder, and rows."""
        self._lang = "en" if str(lang).lower().startswith("en") else "ar"
        strings = _WALLET_STRINGS[self._lang]

        self.title_label.setText(strings["title"])
        self.subtitle_label.setText(strings["subtitle"])
        self.filter_input.setPlaceholderText(strings["filter_placeholder"])
        self._refresh_select_label()
        self.clear_all_btn.setText(strings["clear_all"])

        for row in self._rows.values():
            row.retranslate_ui(self._lang)

        self._update_summary()

    # ------------------------------------------------------------------ #
    # State Management & Persistence
    # ------------------------------------------------------------------ #
    @property
    def owned_doc_ids(self) -> set[str]:
        return set(self._owned_doc_ids)

    def get_owned_doc_ids(self) -> set[str]:
        return set(self._owned_doc_ids)

    def set_owned_doc_ids(
        self,
        owned_doc_ids: set[str] | list[str],
        *,
        persist: bool = False,
    ) -> None:
        self._owned_doc_ids = set(owned_doc_ids)
        for doc_id, cb in self.checkboxes.items():
            cb.blockSignals(True)
            cb.setChecked(doc_id in self._owned_doc_ids)
            cb.blockSignals(False)
        self._update_summary()
        if persist:
            _safe_save_wallet(self._owned_doc_ids, self._wallet_path)

    def _on_item_toggled(self, doc_id: str, checked: bool) -> None:
        if checked:
            self._owned_doc_ids.add(doc_id)
        else:
            self._owned_doc_ids.discard(doc_id)
        self._persist_and_emit()

    def visible_doc_ids(self) -> list[str]:
        """Doc ids whose rows are not hidden by the current filter (taxonomy order)."""
        return [doc_id for doc_id, row in self._rows.items() if not row.isHidden()]

    def select_all(self) -> None:
        """Check every *visible* document (all documents when no filter is active)."""
        targets = set(self.visible_doc_ids())
        self._owned_doc_ids |= targets
        for doc_id in targets:
            cb = self.checkboxes.get(doc_id)
            if cb is not None:
                cb.blockSignals(True)
                cb.setChecked(True)
                cb.blockSignals(False)
        self._persist_and_emit()

    def clear_all(self) -> None:
        """Uncheck all documents, persist, and emit ``wallet_changed``."""
        self._owned_doc_ids.clear()
        for cb in self.checkboxes.values():
            cb.blockSignals(True)
            cb.setChecked(False)
            cb.blockSignals(False)
        self._persist_and_emit()

    def _persist_and_emit(self) -> None:
        self._update_summary()
        self.wallet_changed.emit(set(self._owned_doc_ids))
        _safe_save_wallet(self._owned_doc_ids, self._wallet_path)

    def _update_summary(self) -> None:
        total = len(self.taxonomy)
        owned = len(self._owned_doc_ids & set(self.taxonomy.keys()))
        pct = int(round((owned / total) * 100)) if total > 0 else 0
        self.owned_progress_bar.setRange(0, max(1, total))
        self.owned_progress_bar.setValue(owned)
        self.progress_label.setText(
            _WALLET_STRINGS[self._lang]["progress_fmt"].format(
                owned=owned, total=total, pct=pct
            )
        )

    def _apply_filter(self, text: str) -> None:
        needle = text.strip().lower()
        for doc_id, row in self._rows.items():
            if not needle:
                row.setVisible(True)
                continue
            item = row.item
            haystack = " ".join(
                [item.doc_id, item.name_ar, item.name_en, *item.aliases]
            ).lower()
            row.setVisible(needle in haystack)
        self._refresh_select_label()

    def _refresh_select_label(self) -> None:
        strings = _WALLET_STRINGS[self._lang]
        filtered = bool(self.filter_input.text().strip())
        self.select_all_btn.setText(strings["select_visible" if filtered else "select_all"])
