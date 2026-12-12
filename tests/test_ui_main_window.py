"""Offscreen tests for ui/main_window.py (current 3-tab MainWindow contract)."""

from __future__ import annotations

import time

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QLabel, QWidget

from core.paths import get_resource_path
from ui.main_window import (
    CAIRO_FONT_REL_PATH,
    DISCLAIMER_TEXT,
    MainWindow,
    load_cairo_font,
)


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    assert isinstance(app, QApplication)
    return app


def _pump(qapp: QApplication, predicate, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        qapp.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    return False


def test_window_constructs_with_hidden_error_banner(qapp: QApplication) -> None:
    window = MainWindow()
    try:
        assert not window.error_banner.isVisible()
        window.show_error_banner("Traceback...\nValueError: boom")
        window.show()
        assert window.error_banner.isVisible()
        assert window.error_banner_label.text() == "ValueError: boom"
        window.error_banner_dismiss.click()
        assert not window.error_banner.isVisible()
    finally:
        window.close()


def test_cairo_font_resource_exists_and_loads(qapp: QApplication) -> None:
    assert get_resource_path(CAIRO_FONT_REL_PATH).exists()
    assert load_cairo_font(10).family() == "Cairo"


def test_disclaimer_in_both_languages(qapp: QApplication) -> None:
    window = MainWindow()
    try:
        assert window.disclaimer_label.text() == DISCLAIMER_TEXT
        window.set_language("en")
        assert window.disclaimer_label.text() == DISCLAIMER_TEXT
    finally:
        window.close()


def test_rtl_ltr_toggle_updates_direction(qapp: QApplication) -> None:
    window = MainWindow()
    try:
        directions: list = []
        window.direction_changed.connect(directions.append)
        window.set_language("ar")
        assert window.layoutDirection() == Qt.LayoutDirection.RightToLeft
        window.toggle_language()
        assert window.language == "en"
        assert window.layoutDirection() == Qt.LayoutDirection.LeftToRight
        window.toggle_language()
        assert window.layoutDirection() == Qt.LayoutDirection.RightToLeft
        assert len(directions) == 3
    finally:
        window.set_language("ar")
        window.close()


def test_tab_labels_have_no_ampersand_mnemonics(qapp: QApplication) -> None:
    window = MainWindow()
    try:
        window.set_tab_widget("prerequisites", QWidget(), "شجرة", "Prerequisites and Details")
        for i in range(window.tabs.count()):
            assert "&" not in window.tabs.tabText(i)
    finally:
        window.close()


def test_async_runner_delivers_result_and_progress_hides(qapp: QApplication) -> None:
    window = MainWindow()
    try:
        results: list[int] = []
        finished: list[bool] = []
        window.run_async(lambda: 41 + 1, on_result=results.append, on_finished=lambda: finished.append(True))
        assert _pump(qapp, lambda: bool(results) and bool(finished))
        assert results == [42]
        assert not window.progress_bar.isVisible()
    finally:
        window.close()


def test_async_runner_error_reaches_banner_and_callback(qapp: QApplication) -> None:
    window = MainWindow()
    try:
        window.show()
        errors: list[str] = []

        def _boom() -> None:
            raise RuntimeError("worker failure")

        window.run_async(_boom, on_error=errors.append)
        assert _pump(qapp, lambda: bool(errors))
        assert "worker failure" in errors[0]
        assert window.error_banner.isVisible()
        assert "worker failure" in window.error_banner_label.text()
    finally:
        window.close()


def test_wallet_count_badge_and_signal(qapp: QApplication) -> None:
    window = MainWindow()
    try:
        seen: list[set[str]] = []
        window.wallet_changed.connect(seen.append)
        window.on_wallet_changed({"a", "b"})
        assert seen == [{"a", "b"}]
        assert "2" in window.wallet_badge_button.text()
    finally:
        window.close()


def test_labels_do_not_contain_unsupported_status_glyphs(qapp: QApplication) -> None:
    window = MainWindow()
    try:
        for lbl in window.findChildren(QLabel):
            assert "✅" not in lbl.text() and "❌" not in lbl.text()
    finally:
        window.close()
