"""Main application window, global Nile Navy & Emerald Teal theme, and async runner.

Strictly UI-only: contains zero Information Retrieval math, tokenization, or
scoring logic. All domain operations are delegated via injected views/workers.
"""

from __future__ import annotations

import inspect
import traceback
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, Signal
from PySide6.QtGui import QFont, QFontDatabase, QIcon
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QStatusBar,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from core.models import ProcedureDoc
from core.paths import get_resource_path

__all__ = [
    "MainWindow",
    "load_cairo_font",
    "load_app_icon",
    "build_global_stylesheet",
]

_FONT_LOADED: bool = False

DISCLAIMER_TEXT = (
    "معلومات إرشادية — تحقق من الجهة الرسمية قبل التقديم"
    "  |  "
    "Informational only — verify with the issuing authority."
)

_UI_STRINGS: dict[str, dict[str, str]] = {
    "ar": {
        "window_title": "مصلحة فايندر — مرشد الإجراءات الحكومية والجامعية الذكي",
        "app_title": "مصلحة فايندر",
        "app_subtitle": "محرك الاسترجاع الذكي للإجراءات الحكومية والجامعية المصرية",
        "wallet_btn": "محفظتي ({count})",
        "wallet_tooltip": "فتح محفظة المستندات المملوكة لحساب الجاهزية",
        "lang_btn": "English",
        "lang_tooltip": "التبديل إلى الواجهة الإنجليزية (LTR)",
        "status_ready": "جاهز للبحث والاستعلام",
        "status_running": "جارٍ التنفيذ...",
        "status_selected": "الإجراء المحدد: {title}",
        "error_dismiss": "إغلاق",
        "tab_search": "البحث الذكي",
        "tab_wallet": "محفظة المستندات",
        "tab_prerequisites": "شجرة المتطلبات والتفاصيل",
    },
    "en": {
        "window_title": "MaslahaFinder — Bilingual Egyptian Government & University Procedures IR",
        "app_title": "MaslahaFinder",
        "app_subtitle": "Bilingual Information Retrieval & Prerequisite Advisor for Egyptian Procedures",
        "wallet_btn": "My Wallet ({count})",
        "wallet_tooltip": "Open My Documents Wallet to update readiness scores",
        "lang_btn": "العربية",
        "lang_tooltip": "Switch to Arabic interface (RTL)",
        "status_ready": "Ready",
        "status_running": "Processing...",
        "status_selected": "Selected procedure: {title}",
        "error_dismiss": "Dismiss",
        "tab_search": "Smart Search",
        "tab_wallet": "My Documents Wallet",
        "tab_prerequisites": "Prerequisites and Details",
    },
}


CAIRO_FONT_REL_PATH = "data/dictionaries/fonts/Cairo-Regular.ttf"


def load_cairo_font(point_size: int = 10) -> QFont:
    """Register bundled Cairo-Regular.ttf via get_resource_path and return QFont."""
    global _FONT_LOADED
    if not _FONT_LOADED:
        try:
            font_path = get_resource_path(CAIRO_FONT_REL_PATH)
            if font_path.exists():
                font_id = QFontDatabase.addApplicationFont(str(font_path))
                if font_id != -1:
                    _FONT_LOADED = True
        except Exception:
            pass
    font = QFont("Cairo", point_size)
    font.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
    return font

APP_ICON_REL_PATH = "assets/MaslahaFinder.ico"
APP_ICON_PNG_REL_PATH = "assets/MaslahaFinder.png"


def load_app_icon() -> QIcon:
    """Load the bundled application icon via get_resource_path if present."""
    for rel_path in (APP_ICON_REL_PATH, APP_ICON_PNG_REL_PATH):
        try:
            icon_path = get_resource_path(rel_path)
            if icon_path.is_file():
                icon = QIcon(str(icon_path))
                if not icon.isNull():
                    return icon
        except Exception:
            pass
    return QIcon()
def build_global_stylesheet() -> str:
    """Return the unified Nile Navy (#0B1F3A) & Emerald Teal (#0F766E) QSS."""
    return """
    /* ===== Base Workspace ===== */
    QMainWindow, QWidget#central_workspace {
        background-color: #F4F6F9;
        color: #0F172A;
        font-family: "Cairo", "Segoe UI", "Tahoma", sans-serif;
        font-size: 13px;
    }

    QWidget {
        font-family: "Cairo", "Segoe UI", "Tahoma", sans-serif;
        color: #0F172A;
    }

    /* ===== Executive Nile Navy Header ===== */
    QFrame#header_bar {
        background-color: #0B1F3A;
        border-bottom: 3px solid #0D9488;
    }

    QLabel#app_title_label {
        color: #FFFFFF;
        font-size: 20px;
        font-weight: 700;
        background: transparent;
    }

    QLabel#app_subtitle_label {
        color: #94A3B8;
        font-size: 12px;
        font-weight: 400;
        background: transparent;
    }

    QPushButton#wallet_badge_button {
        background-color: #16325B;
        color: #FFFFFF;
        border: 1px solid #14B8A6;
        border-radius: 8px;
        padding: 7px 14px;
        font-size: 13px;
        font-weight: 700;
    }

    QPushButton#wallet_badge_button:hover {
        background-color: #1E4276;
        border-color: #2DD4BF;
    }

    QPushButton#wallet_badge_button:pressed {
        background-color: #0F2749;
    }

    QPushButton#lang_toggle_button {
        background-color: #0D9488;
        color: #FFFFFF;
        border: 1px solid #14B8A6;
        border-radius: 8px;
        padding: 7px 16px;
        font-size: 13px;
        font-weight: 700;
    }

    QPushButton#lang_toggle_button:hover {
        background-color: #0F766E;
    }

    QPushButton#lang_toggle_button:pressed {
        background-color: #115E59;
    }

    /* ===== Main Navigation Tabs ===== */
    QTabWidget#main_tabs::pane {
        border: 1px solid #CBD5E1;
        border-radius: 8px;
        background-color: #F4F6F9;
        top: -1px;
    }

    QTabWidget#main_tabs > QTabBar::tab {
        background-color: #E2E8F0;
        color: #475569;
        border: 1px solid #CBD5E1;
        border-bottom: none;
        border-top-left-radius: 8px;
        border-top-right-radius: 8px;
        padding: 9px 18px;
        margin-right: 4px;
        margin-left: 4px;
        font-size: 13px;
        font-weight: 600;
    }

    QTabWidget#main_tabs > QTabBar::tab:hover {
        background-color: #F1F5F9;
        color: #0F172A;
    }

    QTabWidget#main_tabs > QTabBar::tab:selected {
        background-color: #FFFFFF;
        color: #0B1F3A;
        font-weight: 700;
        border-bottom: 3px solid #0F766E;
    }


    /* ===== Elevated Cards & Containers ===== */
    QFrame#elevated_card,
    QFrame#kpi_card,
    QFrame#wallet_summary_card,
    QFrame#detail_card,
    QFrame#search_controls_card,

    QFrame#procedure_card {
        background-color: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-radius: 10px;
    }

    QFrame#procedure_card:hover {
        border: 1px solid #0D9488;
        background-color: #FAFCFF;
    }

    QFrame#did_you_mean_banner {
        background-color: #FEF3C7;
        border: 1px solid #F59E0B;
        border-radius: 8px;
    }

    QFrame#cycle_warning_banner {
        background-color: #FEF2F2;
        border: 1px solid #EF4444;
        border-radius: 8px;
    }

    /* ===== Primary & Secondary Buttons ===== */
    QPushButton#primary_btn {
        background-color: #0F766E;
        color: #FFFFFF;
        border: 1px solid #0F766E;
        border-radius: 7px;
        padding: 7px 16px;
        font-weight: 700;
    }

    QPushButton#primary_btn:hover {
        background-color: #0D9488;
        border-color: #0D9488;
    }

    QPushButton#primary_btn:pressed {
        background-color: #115E59;
    }

    QPushButton#primary_btn:disabled {
        background-color: #94A3B8;
        border-color: #94A3B8;
        color: #F8FAFC;
    }

    QPushButton#secondary_btn {
        background-color: #FFFFFF;
        color: #1E293B;
        border: 1px solid #CBD5E1;
        border-radius: 7px;
        padding: 7px 14px;
        font-weight: 600;
    }

    QPushButton#secondary_btn:hover {
        background-color: #F1F5F9;
        border-color: #94A3B8;
    }

    QPushButton#secondary_btn:pressed {
        background-color: #E2E8F0;
    }

    QPushButton#secondary_btn:disabled {
        color: #94A3B8;
        background-color: #F8FAFC;
    }

    QPushButton#link_btn {
        background-color: #EFF6FF;
        color: #1D4ED8;
        border: 1px solid #BFDBFE;
        border-radius: 7px;
        padding: 7px 14px;
        font-weight: 600;
    }

    QPushButton#link_btn:hover {
        background-color: #DBEAFE;
    }

    QPushButton#link_btn:disabled {
        background-color: #F1F5F9;
        border-color: #E2E8F0;
        color: #94A3B8;
    }

    /* ===== Dismissible Error Banner ===== */
    QFrame#error_banner {
        background-color: #FEF2F2;
        border: 1px solid #EF4444;
        border-radius: 8px;
    }

    QLabel#error_banner_label {
        color: #991B1B;
        font-weight: 600;
        background: transparent;
    }

    QPushButton#error_banner_dismiss {
        background-color: transparent;
        color: #991B1B;
        border: 1px solid #FCA5A5;
        border-radius: 6px;
        padding: 4px 12px;
        font-weight: 600;
    }

    QPushButton#error_banner_dismiss:hover {
        background-color: #FEE2E2;
    }

    /* Feedback Toggle Pills on ProcedureCard */
    QPushButton#relevant_pill {
        background-color: #FFFFFF;
        color: #1E293B;
        border: 1px solid #CBD5E1;
        border-radius: 6px;
        padding: 4px 10px;
        font-size: 12px;
        font-weight: 600;
    }

    QPushButton#relevant_pill:hover {
        background-color: #ECFDF5;
        border-color: #10B981;
    }

    QPushButton#relevant_pill:checked {
        background-color: #059669;
        color: #FFFFFF;
        border-color: #059669;
    }

    QPushButton#non_relevant_pill {
        background-color: #FFFFFF;
        color: #1E293B;
        border: 1px solid #CBD5E1;
        border-radius: 6px;
        padding: 4px 10px;
        font-size: 12px;
        font-weight: 600;
    }

    QPushButton#non_relevant_pill:hover {
        background-color: #FEF2F2;
        border-color: #EF4444;
    }

    QPushButton#non_relevant_pill:checked {
        background-color: #DC2626;
        color: #FFFFFF;
        border-color: #DC2626;
    }

    /* ===== Form Inputs & Combos ===== */
    QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
        background-color: #FFFFFF;
        color: #0F172A;
        border: 1px solid #CBD5E1;
        border-radius: 7px;
        padding: 6px 10px;
        min-height: 22px;
    }

    QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
        border: 1px solid #0D9488;
    }

    QComboBox::drop-down {
        border: none;
        width: 24px;
    }

    QComboBox QAbstractItemView {
        background-color: #FFFFFF;
        color: #0F172A;
        border: 1px solid #CBD5E1;
        selection-background-color: #0F766E;
        selection-color: #FFFFFF;
    }

    /* ===== Progress Bars ===== */
    QProgressBar {
        background-color: #E2E8F0;
        border: none;
        border-radius: 5px;
        text-align: center;
        color: #0F172A;
        font-size: 11px;
        font-weight: 700;
        min-height: 10px;
    }

    QProgressBar::chunk {
        background-color: #0D9488;
        border-radius: 5px;
    }

    QProgressBar#global_progress_bar {
        background-color: #E2E8F0;
        border-radius: 4px;
        max-height: 8px;
    }

    /* ===== Tables & Trees ===== */
    QTableWidget, QTreeWidget {
        background-color: #FFFFFF;
        alternate-background-color: #F8FAFC;
        color: #0F172A;
        border: 1px solid #CBD5E1;
        border-radius: 8px;
        gridline-color: #E2E8F0;
        selection-background-color: #CCFBF1;
        selection-color: #0B1F3A;
    }

    QHeaderView::section {
        background-color: #0B1F3A;
        color: #FFFFFF;
        font-weight: 700;
        padding: 8px 12px;
        border: none;
        border-right: 1px solid #1E3A5F;
    }

    QTreeWidget::item, QTableWidget::item {
        padding: 6px 8px;
    }

    /* ===== Scroll Areas & Bars ===== */
    QScrollArea {
        border: none;
        background: transparent;
    }

    QScrollBar:vertical {
        background: #F1F5F9;
        width: 10px;
        border-radius: 5px;
    }

    QScrollBar::handle:vertical {
        background: #94A3B8;
        border-radius: 5px;
        min-height: 24px;
    }

    QScrollBar::handle:vertical:hover {
        background: #64748B;
    }

    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
        height: 0px;
    }

    /* ===== Permanent Footer Disclaimer ===== */
    QFrame#footer_bar {
        background-color: #E2E8F0;
        border-top: 1px solid #CBD5E1;
    }

    QLabel#disclaimer_label {
        color: #334155;
        font-size: 12px;
        font-weight: 600;
        background: transparent;
    }

    QLabel#status_label {
        color: #475569;
        font-size: 12px;
        background: transparent;
    }
    """


class _WorkerSignals(QObject):
    """Qt signal carrier for QRunnable background tasks."""

    result = Signal(object)
    error = Signal(str)
    finished = Signal()
    progress = Signal(int)


class _AsyncWorker(QRunnable):
    """Execute a pure Python callable on QThreadPool and emit typed Qt signals."""

    def __init__(self, fn: Callable[..., Any]) -> None:
        super().__init__()
        self.setAutoDelete(True)
        self.fn = fn
        self.signals = _WorkerSignals()

    def run(self) -> None:
        try:
            sig = inspect.signature(self.fn)
            if len(sig.parameters) >= 1:
                output = self.fn(self.signals.progress.emit)
            else:
                output = self.fn()
        except Exception as exc:
            detail = f"{exc}\n{traceback.format_exc()}"
            self.signals.error.emit(detail)
        else:
            self.signals.result.emit(output)
        finally:
            self.signals.finished.emit()


class MainWindow(QMainWindow):
    """Top-level bilingual RTL/LTR executive window for MaslahaFinder."""

    direction_changed = Signal(object)
    language_changed = Signal(str)
    wallet_changed = Signal(object)
    procedure_selected = Signal(object)
    async_started = Signal(str)
    async_finished = Signal(str)
    async_error = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("MainWindow")
        self.resize(1320, 860)
        self.setMinimumSize(1024, 680)

        app = QApplication.instance()
        cairo = load_cairo_font(10)
        if app is not None:
            app.setFont(cairo)
        self.setFont(cairo)
        app = QApplication.instance()
        cairo = load_cairo_font(10)
        if app is not None:
            app.setFont(cairo)
        self.setFont(cairo)

        app_icon = load_app_icon()
        if not app_icon.isNull():
            self.setWindowIcon(app_icon)
            if app is not None:
                app.setWindowIcon(app_icon)
        self.current_language: str = "ar"
        self.current_direction: Qt.LayoutDirection = Qt.LayoutDirection.RightToLeft
        self._owned_doc_ids: set[str] = set()
        self._tab_widgets: dict[str, QWidget] = {}
        self._tab_labels: dict[str, tuple[str, str]] = {}
        self._active_workers: set[_WorkerSignals] = set()
        self._thread_pool = QThreadPool.globalInstance()

        self._build_ui()
        self.async_error.connect(self.show_error_banner)
        self.setStyleSheet(build_global_stylesheet())
        self._register_default_tabs()
        self.set_language("ar")

    # ------------------------------------------------------------------ #
    # UI Construction
    # ------------------------------------------------------------------ #
    def _build_ui(self) -> None:
        central = QWidget(self)
        central.setObjectName("central_workspace")
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # 1. Deep Nile Navy Header Bar
        self.header_bar = QFrame(central)
        self.header_bar.setObjectName("header_bar")
        header_layout = QHBoxLayout(self.header_bar)
        header_layout.setContentsMargins(20, 12, 20, 12)
        header_layout.setSpacing(14)

        title_col = QVBoxLayout()
        title_col.setContentsMargins(0, 0, 0, 0)
        title_col.setSpacing(2)

        self.app_title_label = QLabel(self.header_bar)
        self.app_title_label.setObjectName("app_title_label")
        title_col.addWidget(self.app_title_label)

        self.app_subtitle_label = QLabel(self.header_bar)
        self.app_subtitle_label.setObjectName("app_subtitle_label")
        title_col.addWidget(self.app_subtitle_label)

        header_layout.addLayout(title_col, stretch=1)

        self.wallet_badge_button = QPushButton(self.header_bar)
        self.wallet_badge_button.setObjectName("wallet_badge_button")
        self.wallet_badge_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.wallet_badge_button.clicked.connect(self.show_wallet_tab)
        header_layout.addWidget(self.wallet_badge_button)

        self.lang_toggle_button = QPushButton(self.header_bar)
        self.lang_toggle_button.setObjectName("lang_toggle_button")
        self.lang_toggle_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.lang_toggle_button.clicked.connect(self.toggle_language)
        header_layout.addWidget(self.lang_toggle_button)

        root_layout.addWidget(self.header_bar)

        # 1b. Dismissible Error Banner (hidden until a UI action fails)
        self.error_banner = QFrame(central)
        self.error_banner.setObjectName("error_banner")
        error_layout = QHBoxLayout(self.error_banner)
        error_layout.setContentsMargins(14, 8, 14, 8)
        error_layout.setSpacing(10)

        self.error_banner_label = QLabel(self.error_banner)
        self.error_banner_label.setObjectName("error_banner_label")
        self.error_banner_label.setWordWrap(True)
        error_layout.addWidget(self.error_banner_label, stretch=1)

        self.error_banner_dismiss = QPushButton(self.error_banner)
        self.error_banner_dismiss.setObjectName("error_banner_dismiss")
        self.error_banner_dismiss.setCursor(Qt.CursorShape.PointingHandCursor)
        self.error_banner_dismiss.clicked.connect(self.hide_error_banner)
        error_layout.addWidget(self.error_banner_dismiss)

        self.error_banner.hide()
        root_layout.addWidget(self.error_banner)

        # 2. Main Tab Workspace
        workspace_container = QWidget(central)
        workspace_layout = QVBoxLayout(workspace_container)
        workspace_layout.setContentsMargins(16, 12, 16, 10)
        workspace_layout.setSpacing(8)

        self.tabs = QTabWidget(workspace_container)
        self.tabs.setObjectName("main_tabs")
        self.tabs.setDocumentMode(False)
        self.tab_widget = self.tabs  # Public alias
        workspace_layout.addWidget(self.tabs, stretch=1)

        root_layout.addWidget(workspace_container, stretch=1)

        # 3. Permanent Bilingual Footer Disclaimer + Progress Strip
        self.footer_bar = QFrame(central)
        self.footer_bar.setObjectName("footer_bar")
        footer_layout = QHBoxLayout(self.footer_bar)
        footer_layout.setContentsMargins(18, 7, 18, 7)
        footer_layout.setSpacing(12)

        self.disclaimer_label = QLabel(DISCLAIMER_TEXT, self.footer_bar)
        self.disclaimer_label.setObjectName("disclaimer_label")
        self.disclaimer_label.setWordWrap(True)
        footer_layout.addWidget(self.disclaimer_label, stretch=3)

        self.status_label = QLabel(self.footer_bar)
        self.status_label.setObjectName("status_label")
        footer_layout.addWidget(self.status_label, stretch=1)

        self.progress_bar = QProgressBar(self.footer_bar)
        self.progress_bar.setObjectName("global_progress_bar")
        self.progress_bar.setFixedWidth(160)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.hide()
        footer_layout.addWidget(self.progress_bar)

        root_layout.addWidget(self.footer_bar)

        # Keep QMainWindow statusBar unobtrusive
        sb = QStatusBar(self)
        sb.setObjectName("hidden_status_bar")
        sb.hide()
        self.setStatusBar(sb)

        self.setCentralWidget(central)

    def _register_default_tabs(self) -> None:
        """Mount lightweight placeholder widgets so standalone tests can switch tabs."""
        defaults = [
            ("search", _UI_STRINGS["ar"]["tab_search"], _UI_STRINGS["en"]["tab_search"]),
            ("wallet", _UI_STRINGS["ar"]["tab_wallet"], _UI_STRINGS["en"]["tab_wallet"]),
            (
                "prerequisites",
                _UI_STRINGS["ar"]["tab_prerequisites"],
                _UI_STRINGS["en"]["tab_prerequisites"],
            ),
        ]
        for key, label_ar, label_en in defaults:
            placeholder = QWidget(self.tabs)
            placeholder.setObjectName(f"placeholder_{key}")
            self.set_tab_widget(key, placeholder, label_ar, label_en)

    # ------------------------------------------------------------------ #
    # Tab Registry & Navigation API
    # ------------------------------------------------------------------ #
    def set_tab_widget(
        self,
        key: str,
        widget: QWidget,
        label_ar: str,
        label_en: str,
    ) -> int:
        """Mount or replace a named tab in ``self._tab_widgets`` and ``self.tabs``."""
        self._tab_labels[key] = (label_ar, label_en)
        title = label_ar if self.current_language == "ar" else label_en

        existing = self._tab_widgets.get(key)
        if existing is not None:
            idx = self.tabs.indexOf(existing)
            if idx != -1:
                was_current = self.tabs.currentIndex() == idx
                self.tabs.removeTab(idx)
                existing.deleteLater()
                new_idx = self.tabs.insertTab(idx, widget, title)
                self._tab_widgets[key] = widget
                if was_current:
                    self.tabs.setCurrentIndex(new_idx)
                self._sync_child_language(widget)
                return new_idx

        new_idx = self.tabs.addTab(widget, title)
        self._tab_widgets[key] = widget
        self._sync_child_language(widget)
        return new_idx

    def get_tab_widget(self, key: str) -> QWidget | None:
        """Return the mounted widget for ``key`` if present."""
        return self._tab_widgets.get(key)

    def show_tab(self, key: str) -> None:
        """Activate the tab registered under ``key``."""
        widget = self._tab_widgets.get(key)
        if widget is not None and self.tabs.indexOf(widget) != -1:
            self.tabs.setCurrentWidget(widget)

    def show_search_tab(self) -> None:
        """Switch to the Smart Search tab."""
        self.show_tab("search")

    def show_wallet_tab(self) -> None:
        """Switch to the My Documents Wallet tab."""
        self.show_tab("wallet")

    def show_prerequisites_tab(self) -> None:
        """Switch to the Prerequisites & Details tab."""
        self.show_tab("prerequisites")


    # ------------------------------------------------------------------ #
    # Bilingual RTL / LTR Switching
    # ------------------------------------------------------------------ #
    @property
    def language(self) -> str:
        return self.current_language

    def set_language(self, lang: str) -> None:
        """Switch the active UI language ('ar' or 'en') and update layout direction."""
        normalized = "en" if str(lang).strip().lower().startswith("en") else "ar"
        self.current_language = normalized
        target_dir = (
            Qt.LayoutDirection.RightToLeft
            if normalized == "ar"
            else Qt.LayoutDirection.LeftToRight
        )
        self._apply_direction(target_dir)
        self.retranslate_ui(normalized)
        self.language_changed.emit(normalized)

    def toggle_language(self) -> None:
        """Toggle between Arabic (RTL) and English (LTR)."""
        next_lang = "en" if self.current_language == "ar" else "ar"
        self.set_language(next_lang)

    def set_direction(self, direction: Qt.LayoutDirection) -> None:
        """Set layout direction explicitly and synchronize language strings."""
        target_lang = "ar" if direction == Qt.LayoutDirection.RightToLeft else "en"
        lang_changed = target_lang != self.current_language
        self.current_language = target_lang
        self._apply_direction(direction)
        self.retranslate_ui(target_lang)
        if lang_changed:
            self.language_changed.emit(target_lang)

    def _apply_direction(self, direction: Qt.LayoutDirection) -> None:
        self.current_direction = direction
        self.setLayoutDirection(direction)
        app = QApplication.instance()
        if app is not None:
            app.setLayoutDirection(direction)
        self.direction_changed.emit(direction)

    def retranslate_ui(self, lang: str) -> None:
        """Update all MainWindow strings, tab titles, and mounted child tabs."""
        normalized = "en" if str(lang).strip().lower().startswith("en") else "ar"
        strings = _UI_STRINGS[normalized]

        self.setWindowTitle(strings["window_title"])
        self.error_banner_dismiss.setText(strings["error_dismiss"])
        self.app_title_label.setText(strings["app_title"])
        self.app_subtitle_label.setText(strings["app_subtitle"])
        self.wallet_badge_button.setText(
            strings["wallet_btn"].format(count=len(self._owned_doc_ids))
        )
        self.wallet_badge_button.setToolTip(strings["wallet_tooltip"])
        self.lang_toggle_button.setText(strings["lang_btn"])
        self.lang_toggle_button.setToolTip(strings["lang_tooltip"])
        self.status_label.setText(strings["status_ready"])
        self.disclaimer_label.setText(DISCLAIMER_TEXT)

        for key, (label_ar, label_en) in self._tab_labels.items():
            widget = self._tab_widgets.get(key)
            if widget is not None:
                idx = self.tabs.indexOf(widget)
                if idx != -1:
                    self.tabs.setTabText(idx, label_ar if normalized == "ar" else label_en)
                self._sync_child_language(widget, normalized)

    def _sync_child_language(self, widget: QWidget, lang: str | None = None) -> None:
        active_lang = lang or self.current_language
        widget.setLayoutDirection(
            Qt.LayoutDirection.RightToLeft
            if active_lang == "ar"
            else Qt.LayoutDirection.LeftToRight
        )
        retranslate = getattr(widget, "retranslate_ui", None)
        if callable(retranslate):
            retranslate(active_lang)

    # ------------------------------------------------------------------ #
    # Cross-View State Slots
    # ------------------------------------------------------------------ #
    def update_wallet_count(self, owned_doc_ids: set[str] | list[str]) -> None:
        """Update the top header wallet counter badge."""
        self._owned_doc_ids = set(owned_doc_ids)
        strings = _UI_STRINGS[self.current_language]
        self.wallet_badge_button.setText(
            strings["wallet_btn"].format(count=len(self._owned_doc_ids))
        )

    def on_wallet_changed(self, owned_doc_ids: set[str] | list[str]) -> None:
        """Handle wallet updates from WalletPanel and broadcast to listeners."""
        self.update_wallet_count(owned_doc_ids)
        self.wallet_changed.emit(set(self._owned_doc_ids))

    def show_error_banner(self, message: str) -> None:
        """Show the dismissible global error banner with the last line of ``message``."""
        text = str(message).strip().splitlines()[-1] if str(message).strip() else ""
        self.error_banner_label.setText(text)
        self.error_banner.show()

    def hide_error_banner(self) -> None:
        """Hide the global error banner and clear its text."""
        self.error_banner.hide()
        self.error_banner_label.setText("")

    def on_procedure_selected(self, procedure: ProcedureDoc | str) -> None:
        """Handle procedure selection from SearchView and switch to Prerequisites."""
        self.procedure_selected.emit(procedure)
        if isinstance(procedure, ProcedureDoc):
            title = (
                procedure.title_ar
                if self.current_language == "ar"
                else procedure.title_en
            )
        else:
            title = str(procedure)
        strings = _UI_STRINGS[self.current_language]
        self.status_label.setText(strings["status_selected"].format(title=title))
        self.show_prerequisites_tab()

    # ------------------------------------------------------------------ #
    # Asynchronous QThreadPool Task Runner
    # ------------------------------------------------------------------ #
    def run_async(
        self,
        fn: Callable[..., Any],
        on_result: Callable[[Any], None] | None = None,
        on_error: Callable[[str], None] | None = None,
        on_finished: Callable[[], None] | None = None,
        label: str = "",
    ) -> _WorkerSignals:
        """Run ``fn`` on QThreadPool with safe UI-thread signal callbacks."""
        worker = _AsyncWorker(fn)
        signals = worker.signals
        self._active_workers.add(signals)

        strings = _UI_STRINGS[self.current_language]
        status_text = label or strings["status_running"]
        self.status_label.setText(status_text)
        self.progress_bar.setRange(0, 0)
        self.progress_bar.show()
        self.async_started.emit(status_text)

        def _handle_progress(pct: int) -> None:
            if 0 <= pct <= 100:
                self.progress_bar.setRange(0, 100)
                self.progress_bar.setValue(pct)

        def _handle_result(payload: Any) -> None:
            if callable(on_result):
                on_result(payload)

        def _handle_error(err_msg: str) -> None:
            self.async_error.emit(err_msg)
            if callable(on_error):
                on_error(err_msg)

        def _handle_finished() -> None:
            self._active_workers.discard(signals)
            if not self._active_workers:
                self.progress_bar.setRange(0, 100)
                self.progress_bar.setValue(100)
                self.progress_bar.hide()
                self.status_label.setText(_UI_STRINGS[self.current_language]["status_ready"])
            self.async_finished.emit(status_text)
            if callable(on_finished):
                on_finished()

        signals.progress.connect(_handle_progress)
        signals.result.connect(_handle_result)
        signals.error.connect(_handle_error)
        signals.finished.connect(_handle_finished)

        self._thread_pool.start(worker)
        return signals