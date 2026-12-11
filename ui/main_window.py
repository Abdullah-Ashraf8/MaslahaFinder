"""PySide6 MainWindow shell for MaslahaFinder (Issue #13).

Provides:
* Bundled ``Cairo-Regular.ttf`` registration via :func:`core.paths.get_resource_path`.
* Dynamic Arabic (RTL) / English (LTR) layout direction switching with zero clipping.
* Reusable ``QThreadPool`` / ``QRunnable`` asynchronous task runner wired to a
  footer ``QProgressBar`` and thread-safe completion signals.
* Clean public tab-mounting slots and ``wallet_changed`` / ``procedure_selected``
  signals so Issues #14, #15, #16, #17, and #19 wire in without modifying this shell.
* Permanent D15 bilingual informational disclaimer in the window footer.

Layer boundary: UI presentation & threading only — zero IR math or scoring logic.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Iterable
from typing import Any

from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, Signal, Slot
from PySide6.QtGui import QCloseEvent, QFont, QFontDatabase
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from core.paths import get_resource_path

__all__ = [
    "CAIRO_FONT_REL_PATH",
    "D15_DISCLAIMER_TEXT",
    "TAB_SPECS",
    "WorkerSignals",
    "AsyncTaskRunnable",
    "MainWindow",
    "load_cairo_font",
]

CAIRO_FONT_REL_PATH = "data/dictionaries/fonts/Cairo-Regular.ttf"
D15_DISCLAIMER_TEXT = (
    "معلومات إرشادية — تحقق من الجهة الرسمية قبل التقديم / "
    "Informational only — verify with the issuing authority."
)

# Canonical tab keys & bilingual titles for #14 (search), #15 (wallet),
# #16 (prerequisites), and #17 (xray).
TAB_SPECS: tuple[tuple[str, str, str, str], ...] = (
    (
        "search",
        "البحث الذكي",
        "Search",
        "ابحث عن الإجراءات الحكومية والجامعية بالعربية أو الإنجليزية أو الفرانكو.\n"
        "Search Egyptian government and university procedures in Arabic, English, or Franco-Arabic.",
    ),
    (
        "wallet",
        "محفظة المستندات",
        "My Wallet",
        "حدد المستندات المتوفرة لديك لحساب الجاهزية وترتيب الإجراءات.\n"
        "Select documents you already own to compute readiness scores and rank procedures.",
    ),
    (
        "prerequisites",
        "سلسلة المتطلبات",
        "Prerequisites",
        "استعرض شجرة المستندات الناقصة والمدة الحرجة والتكلفة التقديرية.\n"
        "Inspect the multi-hop prerequisite tree, critical-path days, sequential days, and fees.",
    ),
    (
        "xray",
        "مختبر تحليل الاسترجاع",
        "IR X-Ray",
        "تتبع خطوات المعالجة والأوزان ومنحنيات التقييم خطوة بخطوة.\n"
        "Inspect term weights, scoring breakdowns, evaluation curves, and trace steps.",
    ),
)


def load_cairo_font(point_size: int = 10) -> QFont:
    """Register bundled ``Cairo-Regular.ttf`` via ``get_resource_path`` and return a ``QFont``.

    Safe to call in headless offscreen tests or when a font file is empty/missing.
    """
    family = "Cairo"
    try:
        font_path = get_resource_path(CAIRO_FONT_REL_PATH)
        if font_path.is_file() and font_path.stat().st_size > 0:
            font_id = QFontDatabase.addApplicationFont(str(font_path))
            if font_id != -1:
                families = QFontDatabase.applicationFontFamilies(font_id)
                if families:
                    family = families[0]
    except OSError:
        pass

    font = QFont(family, point_size)
    app = QApplication.instance()
    if isinstance(app, QApplication):
        app.setFont(font)
    return font


class WorkerSignals(QObject):
    """Thread-safe Qt signals emitted by :class:`AsyncTaskRunnable`."""

    started = Signal()
    progress = Signal(int)
    result = Signal(object)
    error = Signal(str)
    finished = Signal()


class AsyncTaskRunnable(QRunnable):
    """``QRunnable`` wrapper executing a callable on ``QThreadPool`` safely."""

    def __init__(
        self,
        fn: Callable[..., Any],
        *args: Any,
        inject_progress: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.setAutoDelete(False)
        self.fn = fn
        self.args = args
        self.kwargs = dict(kwargs)
        self.inject_progress = inject_progress
        self.signals = WorkerSignals()

    def _emit_progress(self, value: int) -> None:
        clamped = max(0, min(100, int(value)))
        self.signals.progress.emit(clamped)

    @Slot()
    def run(self) -> None:
        self.signals.started.emit()
        try:
            call_kwargs = dict(self.kwargs)
            if self.inject_progress and _accepts_progress_callback(self.fn):
                call_kwargs.setdefault("progress_callback", self._emit_progress)
            output = self.fn(*self.args, **call_kwargs)
        except Exception as exc:  # noqa: BLE001
            self.signals.error.emit(f"{type(exc).__name__}: {exc}")
        else:
            self.signals.result.emit(output)
        finally:
            self.signals.finished.emit()


def _accepts_progress_callback(fn: Callable[..., Any]) -> bool:
    """Return True if ``fn`` accepts a ``progress_callback`` keyword parameter."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.name == "progress_callback":
            return True
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
    return False


class _TabPlaceholderWidget(QWidget):
    """Clean bilingual placeholder widget hosted until real tab views (#14–#17) mount."""

    def __init__(
        self,
        key: str,
        title_ar: str,
        title_en: str,
        description: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.tab_key = key
        self.setObjectName(f"placeholder_{key}")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 28, 28, 28)
        layout.setSpacing(12)

        card = QFrame(self)
        card.setObjectName(f"placeholder_card_{key}")
        card.setStyleSheet(
            "QFrame { background-color: #FFFFFF; border: 1px solid #CBD5E1; "
            "border-radius: 10px; }"
        )
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(24, 24, 24, 24)
        card_layout.setSpacing(10)

        self.heading_label = QLabel(f"{title_ar}  |  {title_en}", card)
        heading_font = QFont(self.font())
        heading_font.setPointSize(13)
        heading_font.setBold(True)
        self.heading_label.setFont(heading_font)
        self.heading_label.setWordWrap(True)
        self.heading_label.setStyleSheet("color: #102A43; border: none;")

        self.body_label = QLabel(description, card)
        self.body_label.setWordWrap(True)
        self.body_label.setStyleSheet("color: #334E68; border: none;")

        card_layout.addWidget(self.heading_label)
        card_layout.addWidget(self.body_label)
        card_layout.addStretch(1)

        layout.addWidget(card)
        layout.addStretch(1)


class MainWindow(QMainWindow):
    """Primary desktop window for MaslahaFinder with RTL/LTR & async runner."""

    wallet_changed = Signal(object)
    procedure_selected = Signal(str)
    direction_changed = Signal(Qt.LayoutDirection)
    language_changed = Signal(str)

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        thread_pool: QThreadPool | None = None,
        initial_direction: Qt.LayoutDirection = Qt.LayoutDirection.RightToLeft,
    ) -> None:
        super().__init__(parent)
        self._thread_pool = thread_pool or QThreadPool.globalInstance()
        self._active_runnables: set[AsyncTaskRunnable] = set()
        self._active_tasks = 0
        self._owned_doc_ids: set[str] = set()
        self._tab_titles: dict[str, tuple[str, str]] = {}
        self._tab_widgets: dict[str, QWidget] = {}

        self.app_font = load_cairo_font(10)
        self.setFont(self.app_font)
        self.setObjectName("MaslahaFinderMainWindow")
        self.resize(1120, 760)
        self.setMinimumSize(860, 580)

        self._build_ui()
        self.set_layout_direction_mode(initial_direction)

    # ------------------------------------------------------------------ #
    # UI Construction                                                    #
    # ------------------------------------------------------------------ #
    def _build_ui(self) -> None:
        central = QWidget(self)
        central.setObjectName("central_container")
        central.setStyleSheet("background-color: #F8FAFC;")
        self.setCentralWidget(central)

        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # 1. Top Header Bar
        self.header_bar = QFrame(central)
        self.header_bar.setObjectName("header_bar")
        self.header_bar.setStyleSheet(
            "QFrame#header_bar { background-color: #102A43; border-bottom: 2px solid #0D9488; }"
        )
        header_layout = QHBoxLayout(self.header_bar)
        header_layout.setContentsMargins(18, 12, 18, 12)
        header_layout.setSpacing(12)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)

        self.title_label = QLabel("مصلحة فايندر  |  MaslahaFinder", self.header_bar)
        self.title_label.setObjectName("header_title_label")
        title_font = QFont(self.app_font)
        title_font.setPointSize(14)
        title_font.setBold(True)
        self.title_label.setFont(title_font)
        self.title_label.setStyleSheet("color: #FFFFFF; background: transparent;")

        self.subtitle_label = QLabel(
            "محرك البحث الذكي للإجراءات الحكومية والجامعية المصرية",
            self.header_bar,
        )
        self.subtitle_label.setObjectName("header_subtitle_label")
        subtitle_font = QFont(self.app_font)
        subtitle_font.setPointSize(9)
        self.subtitle_label.setFont(subtitle_font)
        self.subtitle_label.setStyleSheet("color: #BCCCDC; background: transparent;")

        title_col.addWidget(self.title_label)
        title_col.addWidget(self.subtitle_label)

        self.wallet_badge_button = QPushButton(self.header_bar)
        self.wallet_badge_button.setObjectName("wallet_badge_button")
        self.wallet_badge_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.wallet_badge_button.setStyleSheet(
            "QPushButton#wallet_badge_button {"
            "  background-color: #1E3A5F; color: #E6FFFA; border: 1px solid #0D9488;"
            "  border-radius: 6px; padding: 6px 12px; font-weight: bold;"
            "}"
            "QPushButton#wallet_badge_button:hover { background-color: #244775; }"
        )
        self.wallet_badge_button.clicked.connect(self.show_wallet_tab)

        self.direction_button = QPushButton(self.header_bar)
        self.direction_button.setObjectName("direction_switch_button")
        self.direction_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.direction_button.setStyleSheet(
            "QPushButton#direction_switch_button {"
            "  background-color: #0D9488; color: #FFFFFF; border: none;"
            "  border-radius: 6px; padding: 6px 14px; font-weight: bold;"
            "}"
            "QPushButton#direction_switch_button:hover { background-color: #0F766E; }"
        )
        self.direction_button.clicked.connect(self.toggle_layout_direction)

        header_layout.addLayout(title_col, 1)
        header_layout.addWidget(self.wallet_badge_button, 0)
        header_layout.addWidget(self.direction_button, 0)
        root_layout.addWidget(self.header_bar)

        # 2. Central Tab Workspace (#14, #15, #16, #17)
        workspace_container = QWidget(central)
        workspace_container.setObjectName("workspace_container")
        workspace_layout = QVBoxLayout(workspace_container)
        workspace_layout.setContentsMargins(14, 12, 14, 8)
        workspace_layout.setSpacing(8)

        self.tab_widget = QTabWidget(workspace_container)
        self.tab_widget.setObjectName("main_tab_widget")
        self.tab_widget.setDocumentMode(True)
        self.tab_widget.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )

        for key, title_ar, title_en, desc in TAB_SPECS:
            self._tab_titles[key] = (title_ar, title_en)
            placeholder = _TabPlaceholderWidget(
                key=key,
                title_ar=title_ar,
                title_en=title_en,
                description=desc,
                parent=self.tab_widget,
            )
            self._tab_widgets[key] = placeholder
            self.tab_widget.addTab(placeholder, title_ar)

        workspace_layout.addWidget(self.tab_widget, 1)
        root_layout.addWidget(workspace_container, 1)

        # 3. Bottom Status + Progress + D15 Disclaimer Footer
        self.footer_bar = QFrame(central)
        self.footer_bar.setObjectName("footer_bar")
        self.footer_bar.setStyleSheet(
            "QFrame#footer_bar { background-color: #F1F5F9; border-top: 1px solid #CBD5E1; }"
        )
        footer_layout = QVBoxLayout(self.footer_bar)
        footer_layout.setContentsMargins(16, 6, 16, 8)
        footer_layout.setSpacing(4)

        status_row = QHBoxLayout()
        status_row.setSpacing(10)

        self.status_label = QLabel("جاهز  |  Ready", self.footer_bar)
        self.status_label.setObjectName("status_label")
        status_font = QFont(self.app_font)
        status_font.setPointSize(9)
        self.status_label.setFont(status_font)
        self.status_label.setStyleSheet("color: #334E68; background: transparent;")

        self.progress_bar = QProgressBar(self.footer_bar)
        self.progress_bar.setObjectName("async_progress_bar")
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setMinimumWidth(180)
        self.progress_bar.setMaximumWidth(280)
        self.progress_bar.setVisible(False)

        status_row.addWidget(self.status_label, 1)
        status_row.addWidget(self.progress_bar, 0)

        self.footer_disclaimer_label = QLabel(D15_DISCLAIMER_TEXT, self.footer_bar)
        self.footer_disclaimer_label.setObjectName("footer_disclaimer_label")
        disclaimer_font = QFont(self.app_font)
        disclaimer_font.setPointSize(9)
        self.footer_disclaimer_label.setFont(disclaimer_font)
        self.footer_disclaimer_label.setWordWrap(True)
        self.footer_disclaimer_label.setStyleSheet(
            "color: #486581; background: transparent; padding-top: 2px;"
        )

        footer_layout.addLayout(status_row)
        footer_layout.addWidget(self.footer_disclaimer_label)
        root_layout.addWidget(self.footer_bar)

        self._refresh_wallet_badge()

    # ------------------------------------------------------------------ #
    # Public Properties & Tab Integration API (#14–#17, #19)             #
    # ------------------------------------------------------------------ #
    @property
    def owned_doc_ids(self) -> set[str]:
        """Return a defensive copy of the currently active wallet document IDs."""
        return set(self._owned_doc_ids)

    @property
    def search_tab(self) -> QWidget | None:
        return self._tab_widgets.get("search")

    @property
    def wallet_tab(self) -> QWidget | None:
        return self._tab_widgets.get("wallet")

    @property
    def prerequisite_tab(self) -> QWidget | None:
        return self._tab_widgets.get("prerequisites")

    @property
    def xray_tab(self) -> QWidget | None:
        return self._tab_widgets.get("xray")

    def get_tab_widget(self, key: str) -> QWidget | None:
        """Retrieve the widget currently mounted in tab ``key``."""
        return self._tab_widgets.get(key)

    def set_tab_widget(
        self,
        key: str,
        widget: QWidget,
        title_ar: str | None = None,
        title_en: str | None = None,
    ) -> int:
        """Mount ``widget`` into canonical tab ``key`` (or append if custom).

        Preserves tab index, active selection, and current RTL/LTR direction.
        """
        existing = self._tab_widgets.get(key)
        current_ar, current_en = self._tab_titles.get(key, (key, key))
        new_ar = title_ar if title_ar is not None else current_ar
        new_en = title_en if title_en is not None else current_en
        self._tab_titles[key] = (new_ar, new_en)

        widget.setLayoutDirection(self.layoutDirection())
        label = (
            new_ar
            if self.layoutDirection() == Qt.LayoutDirection.RightToLeft
            else new_en
        )

        if existing is not None:
            idx = self.tab_widget.indexOf(existing)
            if idx != -1:
                was_current = self.tab_widget.currentIndex() == idx
                self.tab_widget.removeTab(idx)
                existing.deleteLater()
                inserted_idx = self.tab_widget.insertTab(idx, widget, label)
                self._tab_widgets[key] = widget
                if was_current:
                    self.tab_widget.setCurrentIndex(inserted_idx)
                return inserted_idx

        inserted_idx = self.tab_widget.addTab(widget, label)
        self._tab_widgets[key] = widget
        return inserted_idx

    @Slot(str)
    def switch_to_tab(self, key: str) -> None:
        """Activate the tab registered under ``key`` if present."""
        widget = self._tab_widgets.get(key)
        if widget is not None:
            idx = self.tab_widget.indexOf(widget)
            if idx != -1:
                self.tab_widget.setCurrentIndex(idx)

    @Slot()
    def show_search_tab(self) -> None:
        self.switch_to_tab("search")

    @Slot()
    def show_wallet_tab(self) -> None:
        self.switch_to_tab("wallet")

    @Slot()
    def show_prerequisites_tab(self) -> None:
        self.switch_to_tab("prerequisites")

    @Slot()
    def show_xray_tab(self) -> None:
        self.switch_to_tab("xray")

    # ------------------------------------------------------------------ #
    # Cross-Tab Synchronization Slots                                    #
    # ------------------------------------------------------------------ #
    @Slot(object)
    def on_wallet_changed(self, owned_doc_ids: Iterable[str]) -> None:
        """Update wallet state, refresh header badge, and broadcast ``wallet_changed``."""
        normalized = {str(doc_id) for doc_id in owned_doc_ids if str(doc_id)}
        if normalized == self._owned_doc_ids:
            self._refresh_wallet_badge()
            return
        self._owned_doc_ids = normalized
        self._refresh_wallet_badge()
        self.wallet_changed.emit(set(self._owned_doc_ids))

    @Slot(str)
    def on_procedure_selected(self, doc_id: str) -> None:
        """Broadcast selected procedure ID and focus the Prerequisites tab."""
        clean_id = str(doc_id).strip()
        if not clean_id:
            return
        self.show_prerequisites_tab()
        self.procedure_selected.emit(clean_id)

    @Slot(str)
    def set_status_message(self, message: str) -> None:
        """Update the footer status label safely."""
        self.status_label.setText(message)

    def _refresh_wallet_badge(self) -> None:
        count = len(self._owned_doc_ids)
        if self.layoutDirection() == Qt.LayoutDirection.RightToLeft:
            self.wallet_badge_button.setText(f"المحفظة: {count} مستند")
        else:
            self.wallet_badge_button.setText(f"Wallet: {count} docs")

    # ------------------------------------------------------------------ #
    # RTL / LTR Layout Direction Switcher                                #
    # ------------------------------------------------------------------ #
    @property
    def current_language(self) -> str:
        """Return ``'ar'`` when RTL is active, otherwise ``'en'``."""
        return (
            "ar"
            if self.layoutDirection() == Qt.LayoutDirection.RightToLeft
            else "en"
        )

    def set_layout_direction_mode(self, direction: Qt.LayoutDirection) -> None:
        """Apply RTL or LTR layout direction across window, app, and child tabs."""
        is_rtl = direction == Qt.LayoutDirection.RightToLeft

        app = QApplication.instance()
        if isinstance(app, QApplication):
            app.setLayoutDirection(direction)

        self.setLayoutDirection(direction)
        if self.centralWidget() is not None:
            self.centralWidget().setLayoutDirection(direction)
        self.header_bar.setLayoutDirection(direction)
        self.tab_widget.setLayoutDirection(direction)
        self.footer_bar.setLayoutDirection(direction)

        for key, widget in self._tab_widgets.items():
            widget.setLayoutDirection(direction)
            idx = self.tab_widget.indexOf(widget)
            if idx != -1 and key in self._tab_titles:
                title_ar, title_en = self._tab_titles[key]
                self.tab_widget.setTabText(idx, title_ar if is_rtl else title_en)

        if is_rtl:
            self.setWindowTitle("مصلحة فايندر — MaslahaFinder")
            self.subtitle_label.setText(
                "محرك البحث الذكي للإجراءات الحكومية والجامعية المصرية"
            )
            self.direction_button.setText("English (LTR)")
            align = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        else:
            self.setWindowTitle("MaslahaFinder — Egyptian Procedures IR Engine")
            self.subtitle_label.setText(
                "Offline Bilingual Search & Prerequisite Guide for Egyptian Procedures"
            )
            self.direction_button.setText("العربية (RTL)")
            align = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter

        self.title_label.setAlignment(align)
        self.subtitle_label.setAlignment(align)
        self.status_label.setAlignment(align)
        self.footer_disclaimer_label.setAlignment(align)
        self._refresh_wallet_badge()

        if self.centralWidget() is not None and self.centralWidget().layout() is not None:
            self.centralWidget().layout().activate()

        self.direction_changed.emit(direction)
        self.language_changed.emit("ar" if is_rtl else "en")

    @Slot(str)
    def set_language(self, lang: str) -> None:
        """Switch UI language/direction using ``'ar'`` (RTL) or ``'en'`` (LTR)."""
        normalized = lang.strip().lower()
        if normalized == "ar":
            self.set_layout_direction_mode(Qt.LayoutDirection.RightToLeft)
        elif normalized == "en":
            self.set_layout_direction_mode(Qt.LayoutDirection.LeftToRight)
        else:
            raise ValueError(f"Unsupported language code: {lang!r} (expected 'ar' or 'en')")

    @Slot()
    def toggle_layout_direction(self) -> Qt.LayoutDirection:
        """Toggle between Arabic RTL and English LTR and return the new direction."""
        next_dir = (
            Qt.LayoutDirection.LeftToRight
            if self.layoutDirection() == Qt.LayoutDirection.RightToLeft
            else Qt.LayoutDirection.RightToLeft
        )
        self.set_layout_direction_mode(next_dir)
        return next_dir

    # ------------------------------------------------------------------ #
    # QThreadPool / QRunnable Asynchronous Task Runner                   #
    # ------------------------------------------------------------------ #
    def run_async(
        self,
        fn: Callable[..., Any],
        *args: Any,
        task_name: str = "",
        on_result: Callable[[Any], None] | None = None,
        on_error: Callable[[str], None] | None = None,
        on_finished: Callable[[], None] | None = None,
        on_progress: Callable[[int], None] | None = None,
        inject_progress: bool = False,
        **kwargs: Any,
    ) -> AsyncTaskRunnable:
        """Submit ``fn(*args, **kwargs)`` to ``QThreadPool`` with progress & completion signals."""
        runnable = AsyncTaskRunnable(
            fn,
            *args,
            inject_progress=inject_progress,
            **kwargs,
        )
        self._active_runnables.add(runnable)
        self._active_tasks += 1

        self.progress_bar.setVisible(True)
        if inject_progress:
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(0)
        else:
            # Indeterminate busy indicator until determinate progress values arrive
            self.progress_bar.setRange(0, 0)

        if task_name:
            self.status_label.setText(task_name)

        runnable.signals.progress.connect(self._handle_task_progress)
        if on_progress is not None:
            runnable.signals.progress.connect(on_progress)
        if on_result is not None:
            runnable.signals.result.connect(on_result)
        if on_error is not None:
            runnable.signals.error.connect(on_error)
        else:
            runnable.signals.error.connect(self._handle_default_task_error)
        if on_finished is not None:
            runnable.signals.finished.connect(on_finished)

        runnable.signals.finished.connect(
            lambda r=runnable: self._handle_task_finished(r)
        )

        self._thread_pool.start(runnable)
        return runnable

    @Slot(int)
    def _handle_task_progress(self, value: int) -> None:
        if self.progress_bar.maximum() == 0:
            self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(max(0, min(100, int(value))))

    @Slot(str)
    def _handle_default_task_error(self, message: str) -> None:
        self.status_label.setText(f"Error: {message}")

    def _handle_task_finished(self, runnable: AsyncTaskRunnable) -> None:
        self._active_runnables.discard(runnable)
        self._active_tasks = max(0, self._active_tasks - 1)
        if self._active_tasks == 0:
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(100)
            self.progress_bar.setVisible(False)
            if self.layoutDirection() == Qt.LayoutDirection.RightToLeft:
                self.status_label.setText("جاهز")
            else:
                self.status_label.setText("Ready")

    def wait_for_tasks(self, timeout_ms: int = 5000) -> bool:
        """Block until queued ``QThreadPool`` tasks complete (useful in tests/shutdown)."""
        done = self._thread_pool.waitForDone(timeout_ms)
        app = QApplication.instance()
        if isinstance(app, QApplication):
            app.processEvents()
        return done

    def closeEvent(self, event: QCloseEvent) -> None:
        """Wait cleanly for any active background tasks before closing."""
        self._thread_pool.waitForDone(3000)
        super().closeEvent(event)