"""Headless offscreen tests for ui/wallet_panel.py (GitHub Issue #15)."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from unittest.mock import patch

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from core.models import DocTaxonomyItem
from core.paths import user_data_path

# Parallel-work safeguard: if retrieval.wallet_ranker (#9) is not yet merged on a
# standalone branch, install a spec-identical module before importing WalletPanel.
try:
    import retrieval.wallet_ranker as _wallet_ranker  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover - active only before #9 merges
    _stub = types.ModuleType("retrieval.wallet_ranker")

    def _fallback_load_wallet(wallet_path: Path) -> set[str]:
        if not wallet_path.is_file():
            return set()
        try:
            data = json.loads(wallet_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return set()
        if isinstance(data, dict) and isinstance(data.get("owned_doc_ids"), list):
            return {str(x) for x in data["owned_doc_ids"]}
        if isinstance(data, list):
            return {str(x) for x in data}
        return set()

    def _fallback_save_wallet(wallet_path: Path, owned_doc_ids: set[str]) -> None:
        wallet_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "owned_doc_ids": sorted(owned_doc_ids),
            "updated_at": "2026-12-11T00:00:00Z",
        }
        wallet_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    _stub.load_wallet = _fallback_load_wallet  # type: ignore[attr-defined]
    _stub.save_wallet = _fallback_save_wallet  # type: ignore[attr-defined]
    sys.modules["retrieval.wallet_ranker"] = _stub

import ui.wallet_panel as wallet_panel_module
from retrieval.wallet_ranker import load_wallet
from ui.wallet_panel import WalletPanel


@pytest.fixture(scope="session")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_checklist_renders_arabic_english_and_aliases(
    qapp: QApplication,
    toy_taxonomy: dict[str, DocTaxonomyItem],
    tmp_user_dir: Path,
) -> None:
    panel = WalletPanel(toy_taxonomy)
    try:
        assert panel.checklist.count() == len(toy_taxonomy)
        assert panel.owned_doc_ids() == set()

        for idx in range(panel.checklist.count()):
            row = panel.checklist.item(idx)
            assert row is not None
            doc_id = row.data(Qt.ItemDataRole.UserRole)
            tax_item = toy_taxonomy[doc_id]
            text = row.text()
            assert tax_item.name_ar in text
            assert tax_item.name_en in text
            for alias in tax_item.aliases:
                assert alias in text
            assert row.checkState() == Qt.CheckState.Unchecked
    finally:
        panel.close()


def test_toggle_persists_via_save_wallet_and_emits_signal(
    qapp: QApplication,
    toy_taxonomy: dict[str, DocTaxonomyItem],
    tmp_user_dir: Path,
) -> None:
    panel = WalletPanel(toy_taxonomy)
    received_payloads: list[set[str]] = []
    panel.wallet_changed.connect(received_payloads.append)

    ordered_ids = list(toy_taxonomy.keys())
    first_id, second_id = ordered_ids[0], ordered_ids[1]

    try:
        with patch.object(
            wallet_panel_module,
            "save_wallet",
            wraps=wallet_panel_module.save_wallet,
        ) as save_spy:
            first_row = panel.item_for_doc_id(first_id)
            second_row = panel.item_for_doc_id(second_id)
            assert first_row is not None
            assert second_row is not None

            # Toggle first item ON
            first_row.setCheckState(Qt.CheckState.Checked)
            assert len(received_payloads) == 1
            assert received_payloads[-1] == {first_id}
            assert save_spy.call_count == 1

            # Toggle second item ON
            second_row.setCheckState(Qt.CheckState.Checked)
            assert len(received_payloads) == 2
            assert received_payloads[-1] == {first_id, second_id}
            assert save_spy.call_count == 2

            # Toggle first item OFF
            first_row.setCheckState(Qt.CheckState.Unchecked)
            assert len(received_payloads) == 3
            assert received_payloads[-1] == {second_id}
            assert save_spy.call_count == 3

        wallet_file = user_data_path("wallet_state.json")
        assert wallet_file.is_file()
        assert load_wallet(wallet_file) == {second_id}
    finally:
        panel.close()


def test_restart_reloads_exact_saved_state_from_user_data_dir(
    qapp: QApplication,
    toy_taxonomy: dict[str, DocTaxonomyItem],
    tmp_user_dir: Path,
) -> None:
    ordered_ids = list(toy_taxonomy.keys())
    expected_owned = {ordered_ids[0], ordered_ids[2], ordered_ids[-1]}

    first_session = WalletPanel(toy_taxonomy)
    try:
        for doc_id in expected_owned:
            first_session.set_doc_owned(doc_id, True)
        assert first_session.owned_doc_ids() == expected_owned
    finally:
        first_session.close()

    # Simulate application restart with a fresh WalletPanel instance
    restarted_session = WalletPanel(toy_taxonomy)
    startup_signals: list[set[str]] = []
    restarted_session.wallet_changed.connect(startup_signals.append)

    try:
        assert startup_signals == []
        assert restarted_session.owned_doc_ids() == expected_owned

        for doc_id in toy_taxonomy:
            row = restarted_session.item_for_doc_id(doc_id)
            assert row is not None
            expected_state = (
                Qt.CheckState.Checked
                if doc_id in expected_owned
                else Qt.CheckState.Unchecked
            )
            assert row.checkState() == expected_state

        wallet_items = {w.doc_id: w.owned for w in restarted_session.wallet_items()}
        assert {k for k, v in wallet_items.items() if v} == expected_owned
    finally:
        restarted_session.close()


def test_filter_box_matches_arabic_english_and_aliases(
    qapp: QApplication,
    toy_taxonomy: dict[str, DocTaxonomyItem],
    tmp_user_dir: Path,
) -> None:
    panel = WalletPanel(toy_taxonomy)
    sample_item = next(iter(toy_taxonomy.values()))
    alias_item = next(
        (item for item in toy_taxonomy.values() if item.aliases),
        sample_item,
    )

    try:
        # Filter by Arabic name
        panel.filter_input.setText(sample_item.name_ar)
        assert sample_item.doc_id in panel.visible_doc_ids()

        # Filter by English name (case-insensitive)
        panel.filter_input.setText(sample_item.name_en.lower())
        assert sample_item.doc_id in panel.visible_doc_ids()

        # Filter by alias
        if alias_item.aliases:
            panel.filter_input.setText(alias_item.aliases[0])
            assert alias_item.doc_id in panel.visible_doc_ids()

        # Non-matching filter hides everything
        panel.filter_input.setText("__no_such_document_xyz__")
        assert panel.visible_doc_ids() == []

        # Clearing filter restores all rows
        panel.filter_input.clear()
        assert len(panel.visible_doc_ids()) == len(toy_taxonomy)
    finally:
        panel.close()


def test_select_all_and_clear_all_persistence_and_filtered_scope(
    qapp: QApplication,
    toy_taxonomy: dict[str, DocTaxonomyItem],
    tmp_user_dir: Path,
) -> None:
    panel = WalletPanel(toy_taxonomy)
    signals: list[set[str]] = []
    panel.wallet_changed.connect(signals.append)
    wallet_file = user_data_path("wallet_state.json")

    try:
        # Select All checks every item with a single signal and persistence write
        panel.select_all_button.click()
        assert len(signals) == 1
        assert panel.owned_doc_ids() == set(toy_taxonomy.keys())
        assert load_wallet(wallet_file) == set(toy_taxonomy.keys())

        # Clicking Select All again when already selected emits no redundant signal
        panel.select_all_button.click()
        assert len(signals) == 1

        # Clear All unchecks every item with a single signal and persistence write
        panel.clear_all_button.click()
        assert len(signals) == 2
        assert panel.owned_doc_ids() == set()
        assert load_wallet(wallet_file) == set()

        # Filtered Select All only checks visible matching documents
        target_item = next(iter(toy_taxonomy.values()))
        panel.filter_input.setText(target_item.doc_id)
        visible_when_filtered = set(panel.visible_doc_ids())
        assert target_item.doc_id in visible_when_filtered

        panel.select_all_button.click()
        assert len(signals) == 3
        assert panel.owned_doc_ids() == visible_when_filtered
        assert load_wallet(wallet_file) == visible_when_filtered
    finally:
        panel.close()


def test_edge_cases_empty_taxonomy_corrupted_wallet_and_rtl(
    qapp: QApplication,
    toy_taxonomy: dict[str, DocTaxonomyItem],
    tmp_user_dir: Path,
) -> None:
    # 1. Empty taxonomy renders cleanly and handles batch buttons safely
    empty_panel = WalletPanel({})
    try:
        assert empty_panel.checklist.count() == 0
        assert empty_panel.owned_doc_ids() == set()
        empty_panel.select_all()
        empty_panel.clear_all()
        assert empty_panel.owned_doc_ids() == set()
    finally:
        empty_panel.close()

    # 2. Corrupted wallet_state.json recovers to empty checked set without crashing
    wallet_file = user_data_path("wallet_state.json")
    wallet_file.write_text("{corrupted_json:::", encoding="utf-8")

    panel = WalletPanel(toy_taxonomy)
    try:
        assert panel.owned_doc_ids() == set()
        panel.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        assert panel.layoutDirection() == Qt.LayoutDirection.RightToLeft
        panel.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        assert panel.layoutDirection() == Qt.LayoutDirection.LeftToRight
    finally:
        panel.close()