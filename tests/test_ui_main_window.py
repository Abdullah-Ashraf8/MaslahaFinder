"""Headless PySide6 tests for MainWindow (Issue #13)."""

from __future__ import annotations

import os
import threading
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QApplication, QLabel, QPushButton, QWidget

from core.paths import get_resource_path
from ui.main_window import (
    CAIRO_FONT_REL_PATH,
    D15_DISCLAIMER_TEXT,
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


def _assert_no_clipped_widgets(window: MainWindow) -> None:
    """Assert every visible widget inside ``window`` has positive size and fits inside bounds."""
    win_rect = window.rect()
    assert win_rect.width() > 0
    assert win_rect.height() > 0

    for widget in window.findChildren(QWidget):
        if not widget.isVisible():
            continue
        w = widget.width()
        h = widget.height()
        assert w > 0 and h > 0, (
            f"Widget {widget.objectName() or type(widget).__name__} has zero size ({w}x{h})"
        )
        top_left = widget.mapTo(window, QPoint(0, 0))
        bottom_right = widget.mapTo(window, QPoint(w - 1, h - 1))
        assert top_left.x() >= 0, (
            f"Widget {widget.objectName() or type(widget).__name__} clipped on left: {top_left.x()}"
        )
        assert top_left.y() >= 0, (
            f"Widget {widget.objectName() or type(widget).__name__} clipped on top: {top_left.y()}"
        )
        assert bottom_right.x() < win_rect.width(), (
            f"Widget {widget.objectName() or type(widget).__name__} clipped on right: "
            f"{bottom_right.x()} >= {win_rect.width()}"
        )
        assert bottom_right.y() < win_rect.height(), (
            f"Widget {widget.objectName() or type(widget).__name__} clipped on bottom: "
            f"{bottom_right.y()} >= {win_rect.height()}"
        )


class TestMainWindowShell:
    """Acceptance criteria tests for Issue #13."""

    def test_cairo_font_loads_via_resource_path(self, qapp: QApplication) -> None:
        font_path = get_resource_path(CAIRO_FONT_REL_PATH)
        assert font_path.name == "Cairo-Regular.ttf"

        font = load_cairo_font(10)
        assert font.family() == "Cairo"
        assert font.pointSize() == 10
        assert qapp.font().family() == "Cairo"

    def test_d15_footer_disclaimer_in_both_languages(self, qapp: QApplication) -> None:
        window = MainWindow()
        try:
            window.show()
            qapp.processEvents()

            disclaimer = window.footer_disclaimer_label.text()
            assert disclaimer == D15_DISCLAIMER_TEXT
            assert "معلومات إرشادية — تحقق من الجهة الرسمية قبل التقديم" in disclaimer
            assert "Informational only — verify with the issuing authority." in disclaimer
            assert window.footer_disclaimer_label.isVisible()
        finally:
            window.close()

    def test_rtl_ltr_toggle_updates_direction_and_clips_nothing(
        self, qapp: QApplication
    ) -> None:
        window = MainWindow()
        try:
            window.show()
            qapp.processEvents()

            # Starts in Arabic RTL
            assert window.layoutDirection() == Qt.LayoutDirection.RightToLeft
            assert window.current_language == "ar"
            assert window.tab_widget.tabText(0) == "البحث الذكي"
            assert window.direction_button.text() == "English (LTR)"
            _assert_no_clipped_widgets(window)

            # Toggle via button click -> English LTR
            window.direction_button.click()
            qapp.processEvents()

            assert window.layoutDirection() == Qt.LayoutDirection.LeftToRight
            assert window.current_language == "en"
            assert window.tab_widget.tabText(0) == "Search"
            assert window.direction_button.text() == "العربية (RTL)"
            _assert_no_clipped_widgets(window)

            # Toggle back via method -> Arabic RTL
            new_dir = window.toggle_layout_direction()
            qapp.processEvents()

            assert new_dir == Qt.LayoutDirection.RightToLeft
            assert window.layoutDirection() == Qt.LayoutDirection.RightToLeft
            assert window.tab_widget.tabText(0) == "البحث الذكي"
            _assert_no_clipped_widgets(window)
        finally:
            window.close()

    def test_async_runner_updates_progress_and_emits_result_on_ui_thread(
        self, qapp: QApplication
    ) -> None:
        window = MainWindow()
        try:
            window.show()
            qapp.processEvents()

            ui_thread_id = threading.get_ident()
            worker_thread_ids: list[int] = []
            progress_events: list[int] = []
            results: list[object] = []
            finished_count = 0

            def _background_work(
                x: int, y: int, progress_callback=None
            ) -> int:
                worker_thread_ids.append(threading.get_ident())
                if progress_callback is not None:
                    progress_callback(25)
                    time.sleep(0.01)
                    progress_callback(75)
                    time.sleep(0.01)
                    progress_callback(100)
                return x + y

            def _on_progress(val: int) -> None:
                assert threading.get_ident() == ui_thread_id
                progress_events.append(val)

            def _on_result(val: object) -> None:
                assert threading.get_ident() == ui_thread_id
                results.append(val)

            def _on_finished() -> None:
                nonlocal finished_count
                assert threading.get_ident() == ui_thread_id
                finished_count += 1

            window.run_async(
                _background_work,
                19,
                23,
                task_name="Running test task...",
                inject_progress=True,
                on_progress=_on_progress,
                on_result=_on_result,
                on_finished=_on_finished,
            )

            assert window.wait_for_tasks(5000) is True
            # Drain queued signals onto the main thread
            for _ in range(10):
                qapp.processEvents()
                if finished_count == 1 and results:
                    break
                time.sleep(0.01)

            assert worker_thread_ids and worker_thread_ids[0] != ui_thread_id
            assert progress_events == [25, 75, 100]
            assert results == [42]
            assert finished_count == 1
            assert window.progress_bar.value() == 100
            assert window.progress_bar.isVisible() is False
        finally:
            window.close()

    def test_async_runner_handles_worker_exceptions_cleanly(
        self, qapp: QApplication
    ) -> None:
        window = MainWindow()
        try:
            window.show()
            qapp.processEvents()

            errors: list[str] = []
            finished = 0

            def _failing_task() -> None:
                raise RuntimeError("boom in worker")

            def _on_finished() -> None:
                nonlocal finished
                finished += 1

            window.run_async(
                _failing_task,
                on_error=errors.append,
                on_finished=_on_finished,
            )

            assert window.wait_for_tasks(5000) is True
            for _ in range(10):
                qapp.processEvents()
                if finished == 1 and errors:
                    break
                time.sleep(0.01)

            assert errors == ["RuntimeError: boom in worker"]
            assert finished == 1
            assert window.progress_bar.isVisible() is False
        finally:
            window.close()

    def test_wallet_changed_signal_and_tab_mounting_slots(
        self, qapp: QApplication
    ) -> None:
        window = MainWindow()
        try:
            window.show()
            qapp.processEvents()

            received_wallets: list[set[str]] = []
            window.wallet_changed.connect(received_wallets.append)

            window.on_wallet_changed({"doc_id_1", "doc_id_2"})
            assert window.owned_doc_ids == {"doc_id_1", "doc_id_2"}
            assert received_wallets == [{"doc_id_1", "doc_id_2"}]
            assert "2" in window.wallet_badge_button.text()

            # Duplicate wallet emission is suppressed
            window.on_wallet_changed({"doc_id_1", "doc_id_2"})
            assert len(received_wallets) == 1

            # Custom tab replacement (#14-#17 integration hook)
            custom_search = QLabel("Custom Search View")
            idx = window.set_tab_widget("search", custom_search)
            assert idx == 0
            assert window.search_tab is custom_search
            assert window.get_tab_widget("search") is custom_search

            # Procedure selection switches to Prerequisites tab and emits signal
            selected_procs: list[str] = []
            window.procedure_selected.connect(selected_procs.append)
            window.on_procedure_selected("proc_military_postpone")
            assert selected_procs == ["proc_military_postpone"]
            assert window.tab_widget.currentWidget() is window.prerequisite_tab
        finally:
            window.close()