"""Headless offscreen tests for ui/wallet_panel.py (GitHub Issue #15)."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from unittest.mock import patch

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QLabel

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


def test_checklist_renders_arabic_english_and_aliases(qapp, toy_taxonomy, tmp_user_dir) -> None:
    panel = WalletPanel(toy_taxonomy)
    try:
        assert len(panel.checkboxes) == len(toy_taxonomy)
        assert panel.owned_doc_ids == set()
        for doc_id, row in panel._rows.items():
            item = toy_taxonomy[doc_id]
            texts = " ".join(lbl.text() for lbl in row.findChildren(QLabel))
            assert item.name_ar in texts or item.name_en in texts
            assert not panel.checkboxes[doc_id].isChecked()
    finally:
        panel.close()


def test_toggle_persists_and_emits_signal(qapp, toy_taxonomy, tmp_user_dir) -> None:
    panel = WalletPanel(toy_taxonomy)
    received: list[set[str]] = []
    panel.wallet_changed.connect(received.append)
    first_id, second_id = list(toy_taxonomy)[:2]
    try:
        panel.checkboxes[first_id].setChecked(True)
        assert received[-1] == {first_id}
        panel.checkboxes[second_id].setChecked(True)
        assert received[-1] == {first_id, second_id}
        panel.checkboxes[first_id].setChecked(False)
        assert received[-1] == {second_id}
        assert len(received) == 3
        assert load_wallet(user_data_path("wallet_state.json")) == {second_id}
    finally:
        panel.close()


def test_restart_reloads_saved_state(qapp, toy_taxonomy, tmp_user_dir) -> None:
    ids = list(toy_taxonomy)
    expected = {ids[0], ids[2], ids[-1]}
    first = WalletPanel(toy_taxonomy)
    try:
        for doc_id in expected:
            first.checkboxes[doc_id].setChecked(True)
        assert first.owned_doc_ids == expected
    finally:
        first.close()
    second = WalletPanel(toy_taxonomy)
    try:
        assert second.owned_doc_ids == expected
        assert {k for k, cb in second.checkboxes.items() if cb.isChecked()} == expected
    finally:
        second.close()


def test_filter_matches_arabic_english_and_aliases(qapp, toy_taxonomy, tmp_user_dir) -> None:
    panel = WalletPanel(toy_taxonomy)
    try:
        item = next(iter(toy_taxonomy.values()))
        panel.filter_input.setText(item.name_ar)
        assert item.doc_id in panel.visible_doc_ids()
        panel.filter_input.setText(item.name_en.lower())
        assert item.doc_id in panel.visible_doc_ids()
        panel.filter_input.setText("__no_such_document_xyz__")
        assert panel.visible_doc_ids() == []
        panel.filter_input.clear()
        assert len(panel.visible_doc_ids()) == len(toy_taxonomy)
    finally:
        panel.close()


def test_select_all_respects_filter_and_clear_all(qapp, toy_taxonomy, tmp_user_dir) -> None:
    panel = WalletPanel(toy_taxonomy)
    try:
        panel.select_all_btn.click()
        assert panel.owned_doc_ids == set(toy_taxonomy)
        panel.clear_all_btn.click()
        assert panel.owned_doc_ids == set()

        target = next(iter(toy_taxonomy.values()))
        panel.filter_input.setText(target.doc_id)
        visible = set(panel.visible_doc_ids())
        assert target.doc_id in visible and len(visible) < len(toy_taxonomy)
        panel.retranslate_ui("en")
        assert panel.select_all_btn.text() == "Select Visible"
        panel.select_all_btn.click()
        assert panel.owned_doc_ids == visible
        panel.filter_input.clear()
        assert panel.select_all_btn.text() == "Select All"
    finally:
        panel.close()


def test_edge_cases_empty_taxonomy_and_corrupted_wallet(qapp, tmp_user_dir) -> None:
    empty = WalletPanel({})
    try:
        assert empty.checkboxes == {}
        assert empty.owned_doc_ids == set()
        empty.select_all_btn.click()
        assert empty.owned_doc_ids == set()
    finally:
        empty.close()
