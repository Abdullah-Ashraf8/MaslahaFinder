"""My Documents Wallet panel for MaslahaFinder (GitHub Issue #15).

Displays a bilingual (Arabic, English, and aliases) checklist of canonical
documents from ``doc_taxonomy.json``, supports live filtering and batch
Select All / Clear All actions, persists every change via
``retrieval.wallet_ranker.save_wallet()`` to ``user_data_path("wallet_state.json")``,
and emits ``wallet_changed`` so downstream views refresh automatically.

Architectural boundary: contains zero IR math, normalization, stemming, or
ranking logic.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from core.models import DocTaxonomyItem, WalletItem
from core.paths import get_resource_path, user_data_path
from retrieval.wallet_ranker import load_wallet, save_wallet

__all__ = ["WalletPanel", "WALLET_STATE_FILENAME"]

WALLET_STATE_FILENAME = "wallet_state.json"
DEFAULT_TAXONOMY_REL_PATH = "data/corpus/doc_taxonomy.json"


def _coerce_taxonomy_map(
    taxonomy: Mapping[str, DocTaxonomyItem] | Iterable[DocTaxonomyItem] | None,
) -> dict[str, DocTaxonomyItem]:
    """Normalize supported taxonomy inputs into an ordered ``doc_id -> item`` dict."""
    if taxonomy is None:
        return _load_default_taxonomy()
    if isinstance(taxonomy, Mapping):
        return {
            str(doc_id): (
                item if isinstance(item, DocTaxonomyItem) else DocTaxonomyItem.from_dict(item)
            )
            for doc_id, item in taxonomy.items()
        }
    result: dict[str, DocTaxonomyItem] = {}
    for raw in taxonomy:
        item = raw if isinstance(raw, DocTaxonomyItem) else DocTaxonomyItem.from_dict(raw)
        result[item.doc_id] = item
    return result


def _load_default_taxonomy() -> dict[str, DocTaxonomyItem]:
    """Read bundled ``data/corpus/doc_taxonomy.json`` if available on disk."""
    taxonomy_path = get_resource_path(DEFAULT_TAXONOMY_REL_PATH)
    if not taxonomy_path.is_file():
        return {}
    try:
        payload = json.loads(taxonomy_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}

    records = payload.get("taxonomy", payload) if isinstance(payload, Mapping) else payload
    if not isinstance(records, list):
        return {}

    items: dict[str, DocTaxonomyItem] = {}
    for entry in records:
        if isinstance(entry, Mapping):
            item = DocTaxonomyItem.from_dict(entry)
            items[item.doc_id] = item
    return items


class WalletPanel(QWidget):
    """Interactive checklist allowing users to mark owned prerequisite documents."""

    wallet_changed = Signal(object)  # Emits set[str] of currently owned doc_ids

    def __init__(
        self,
        taxonomy: Mapping[str, DocTaxonomyItem] | Iterable[DocTaxonomyItem] | None = None,
        *,
        wallet_path: Path | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("walletPanel")
        self.setFont(QFont("Cairo", 10))

        self._wallet_path: Path = (
            Path(wallet_path)
            if wallet_path is not None
            else user_data_path(WALLET_STATE_FILENAME)
        )
        self._taxonomy: dict[str, DocTaxonomyItem] = _coerce_taxonomy_map(taxonomy)
        self._items_by_id: dict[str, QListWidgetItem] = {}

        persisted_ids = load_wallet(self._wallet_path)
        self._owned_doc_ids: set[str] = {
            doc_id for doc_id in persisted_ids if doc_id in self._taxonomy
        }

        self._build_ui()
        self._rebuild_checklist()

    # ------------------------------------------------------------------ #
    # UI Construction
    # ------------------------------------------------------------------ #
    def _build_ui(self) -> None:
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(12, 12, 12, 12)
        root_layout.setSpacing(8)

        self.header_label = QLabel("محفظة مستنداتي  |  My Documents Wallet", self)
        self.header_label.setObjectName("walletHeaderLabel")
        header_font = QFont("Cairo", 12)
        header_font.setBold(True)
        self.header_label.setFont(header_font)
        root_layout.addWidget(self.header_label)

        self.subtitle_label = QLabel(
            "حدد المستندات المتوفرة لديك لحساب جاهزية الإجراءات / "
            "Check documents you already hold to compute procedure readiness",
            self,
        )
        self.subtitle_label.setObjectName("walletSubtitleLabel")
        self.subtitle_label.setWordWrap(True)
        root_layout.addWidget(self.subtitle_label)

        self.summary_label = QLabel(self)
        self.summary_label.setObjectName("walletSummaryLabel")
        summary_font = QFont("Cairo", 10)
        summary_font.setBold(True)
        self.summary_label.setFont(summary_font)
        root_layout.addWidget(self.summary_label)

        self.filter_input = QLineEdit(self)
        self.filter_input.setObjectName("walletFilterInput")
        self.filter_input.setClearButtonEnabled(True)
        self.filter_input.setPlaceholderText(
            "ابحث باسم المستند أو الاسم الشائع... / Filter by Arabic, English, or alias..."
        )
        self.filter_input.textChanged.connect(self.apply_filter)
        root_layout.addWidget(self.filter_input)

        controls_layout = QHBoxLayout()
        controls_layout.setSpacing(8)

        self.select_all_button = QPushButton("تحديد الكل  |  Select All", self)
        self.select_all_button.setObjectName("walletSelectAllButton")
        self.select_all_button.clicked.connect(self.select_all)
        controls_layout.addWidget(self.select_all_button)

        self.clear_all_button = QPushButton("مسح الكل  |  Clear All", self)
        self.clear_all_button.setObjectName("walletClearAllButton")
        self.clear_all_button.clicked.connect(self.clear_all)
        controls_layout.addWidget(self.clear_all_button)

        root_layout.addLayout(controls_layout)

        self.checklist = QListWidget(self)
        self.checklist.setObjectName("walletChecklist")
        self.checklist.setAlternatingRowColors(True)
        self.checklist.setWordWrap(True)
        self.checklist.setStyleSheet(
            "QListWidget::item { padding: 6px 8px; }"
        )
        self.checklist.itemChanged.connect(self._on_item_changed)
        root_layout.addWidget(self.checklist, stretch=1)

    def _rebuild_checklist(self) -> None:
        """Populate ``QListWidget`` rows from ``self._taxonomy`` and ``self._owned_doc_ids``."""
        self.checklist.blockSignals(True)
        self.checklist.clear()
        self._items_by_id.clear()

        for doc_id, item in self._taxonomy.items():
            primary = f"{item.name_ar} — {item.name_en}"
            if item.aliases:
                aliases_joined = "، ".join(item.aliases)
                display_text = f"{primary}\n{aliases_joined}"
            else:
                display_text = primary

            list_item = QListWidgetItem(display_text)
            list_item.setFlags(
                list_item.flags()
                | Qt.ItemFlag.ItemIsUserCheckable
                | Qt.ItemFlag.ItemIsEnabled
                | Qt.ItemFlag.ItemIsSelectable
            )
            is_owned = doc_id in self._owned_doc_ids
            list_item.setCheckState(
                Qt.CheckState.Checked if is_owned else Qt.CheckState.Unchecked
            )
            list_item.setData(Qt.ItemDataRole.UserRole, doc_id)

            haystack = " ".join(
                [doc_id, item.name_ar, item.name_en, *item.aliases]
            ).casefold()
            list_item.setData(Qt.ItemDataRole.UserRole + 1, haystack)

            tooltip_lines = [
                f"{item.name_ar} ({item.name_en})",
                f"ID: {doc_id}",
            ]
            if item.aliases:
                tooltip_lines.append("Aliases: " + ", ".join(item.aliases))
            if item.produced_by_proc_id:
                tooltip_lines.append(f"Issued by: {item.produced_by_proc_id}")
            list_item.setToolTip("\n".join(tooltip_lines))

            self.checklist.addItem(list_item)
            self._items_by_id[doc_id] = list_item

        self.checklist.blockSignals(False)
        self.apply_filter(self.filter_input.text())

    # ------------------------------------------------------------------ #
    # State Queries & Mutators
    # ------------------------------------------------------------------ #
    @property
    def wallet_path(self) -> Path:
        """Return the ``wallet_state.json`` path managed by this panel."""
        return self._wallet_path

    def owned_doc_ids(self) -> set[str]:
        """Return a defensive copy of currently owned ``doc_id``s."""
        return set(self._owned_doc_ids)

    def wallet_items(self) -> list[WalletItem]:
        """Return ``WalletItem`` snapshots for all taxonomy documents in order."""
        return [
            WalletItem(
                doc_id=doc_id,
                name_ar=item.name_ar,
                name_en=item.name_en,
                owned=(doc_id in self._owned_doc_ids),
            )
            for doc_id, item in self._taxonomy.items()
        ]

    def visible_doc_ids(self) -> list[str]:
        """Return ``doc_id``s currently visible under the active filter."""
        visible: list[str] = []
        for idx in range(self.checklist.count()):
            row = self.checklist.item(idx)
            if row is not None and not row.isHidden():
                doc_id = row.data(Qt.ItemDataRole.UserRole)
                if isinstance(doc_id, str):
                    visible.append(doc_id)
        return visible

    def item_for_doc_id(self, doc_id: str) -> QListWidgetItem | None:
        """Return the ``QListWidgetItem`` corresponding to ``doc_id``, if any."""
        return self._items_by_id.get(doc_id)

    def set_taxonomy(
        self,
        taxonomy: Mapping[str, DocTaxonomyItem] | Iterable[DocTaxonomyItem],
    ) -> None:
        """Replace the displayed taxonomy and synchronize check states from disk."""
        self._taxonomy = _coerce_taxonomy_map(taxonomy)
        persisted_ids = load_wallet(self._wallet_path)
        self._owned_doc_ids = {
            doc_id for doc_id in persisted_ids if doc_id in self._taxonomy
        }
        self._rebuild_checklist()

    def reload_wallet(self) -> set[str]:
        """Reload saved wallet state from disk without emitting ``wallet_changed``."""
        persisted_ids = load_wallet(self._wallet_path)
        self._owned_doc_ids = {
            doc_id for doc_id in persisted_ids if doc_id in self._taxonomy
        }
        self.checklist.blockSignals(True)
        for doc_id, list_item in self._items_by_id.items():
            list_item.setCheckState(
                Qt.CheckState.Checked
                if doc_id in self._owned_doc_ids
                else Qt.CheckState.Unchecked
            )
        self.checklist.blockSignals(False)
        self._update_summary()
        return self.owned_doc_ids()

    def set_doc_owned(self, doc_id: str, owned: bool) -> bool:
        """Set the checked state of ``doc_id``; persists and emits if changed."""
        list_item = self._items_by_id.get(doc_id)
        if list_item is None:
            return False
        target_state = Qt.CheckState.Checked if owned else Qt.CheckState.Unchecked
        if list_item.checkState() != target_state:
            list_item.setCheckState(target_state)
        return doc_id in self._owned_doc_ids

    def toggle_doc(self, doc_id: str) -> bool:
        """Toggle the owned state of ``doc_id``; persists and emits ``wallet_changed``."""
        currently_owned = doc_id in self._owned_doc_ids
        return self.set_doc_owned(doc_id, not currently_owned)

    # ------------------------------------------------------------------ #
    # Filter & Batch Actions
    # ------------------------------------------------------------------ #
    def apply_filter(self, text: str) -> int:
        """Show checklist rows matching ``text`` across AR, EN, and aliases."""
        needle = text.strip().casefold()
        visible_count = 0

        for idx in range(self.checklist.count()):
            row = self.checklist.item(idx)
            if row is None:
                continue
            haystack = str(row.data(Qt.ItemDataRole.UserRole + 1) or "")
            matches = (not needle) or (needle in haystack)
            row.setHidden(not matches)
            if matches:
                visible_count += 1

        self._update_summary(visible_count=visible_count)
        return visible_count

    def select_all(self) -> None:
        """Check all currently visible items, persist once, and emit ``wallet_changed``."""
        old_owned = set(self._owned_doc_ids)
        self.checklist.blockSignals(True)
        for idx in range(self.checklist.count()):
            row = self.checklist.item(idx)
            if row is None or row.isHidden():
                continue
            doc_id = row.data(Qt.ItemDataRole.UserRole)
            if isinstance(doc_id, str) and doc_id in self._taxonomy:
                row.setCheckState(Qt.CheckState.Checked)
                self._owned_doc_ids.add(doc_id)
        self.checklist.blockSignals(False)

        self._update_summary()
        if self._owned_doc_ids != old_owned:
            self._persist_and_emit()

    def clear_all(self) -> None:
        """Uncheck all currently visible items, persist once, and emit ``wallet_changed``."""
        old_owned = set(self._owned_doc_ids)
        self.checklist.blockSignals(True)
        for idx in range(self.checklist.count()):
            row = self.checklist.item(idx)
            if row is None or row.isHidden():
                continue
            doc_id = row.data(Qt.ItemDataRole.UserRole)
            if isinstance(doc_id, str):
                row.setCheckState(Qt.CheckState.Unchecked)
                self._owned_doc_ids.discard(doc_id)
        self.checklist.blockSignals(False)

        self._update_summary()
        if self._owned_doc_ids != old_owned:
            self._persist_and_emit()

    # ------------------------------------------------------------------ #
    # Internal Handlers
    # ------------------------------------------------------------------ #
    def _on_item_changed(self, list_item: QListWidgetItem) -> None:
        doc_id = list_item.data(Qt.ItemDataRole.UserRole)
        if not isinstance(doc_id, str) or doc_id not in self._taxonomy:
            return

        is_checked = list_item.checkState() == Qt.CheckState.Checked
        if is_checked:
            if doc_id in self._owned_doc_ids:
                return
            self._owned_doc_ids.add(doc_id)
        else:
            if doc_id not in self._owned_doc_ids:
                return
            self._owned_doc_ids.discard(doc_id)

        self._update_summary()
        self._persist_and_emit()

    def _persist_and_emit(self) -> None:
        snapshot = set(self._owned_doc_ids)
        save_wallet(self._wallet_path, snapshot)
        self.wallet_changed.emit(snapshot)

    def _update_summary(self, *, visible_count: int | None = None) -> None:
        total = len(self._taxonomy)
        owned = len(self._owned_doc_ids)
        if visible_count is None:
            visible_count = len(self.visible_doc_ids())

        if visible_count < total:
            self.summary_label.setText(
                f"المستندات المتوفرة: {owned} / {total} (المعروض: {visible_count})  |  "
                f"Owned: {owned} / {total} (Showing: {visible_count})"
            )
        else:
            self.summary_label.setText(
                f"المستندات المتوفرة: {owned} / {total}  |  Owned: {owned} / {total}"
            )