"""Application entry point and top-level wiring for MaslahaFinder (Issue #19)."""

from __future__ import annotations

import inspect
import logging
import sys
import threading
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, Signal
from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtWidgets import QApplication, QLabel, QMainWindow, QTabWidget, QWidget

import core.preprocessing as _preprocessing
from core.indexer import InvertedIndex, build_index, load_index, save_index
from core.ingestion import load_corpus, load_taxonomy
from core.models import DocTaxonomyItem, ProcedureDoc
from core.paths import get_resource_path, user_data_path
from retrieval.wallet_ranker import load_wallet
from ui.main_window import MainWindow
from ui.prerequisite_view import PrerequisiteView
from ui.search_view import SearchView
from ui.wallet_panel import WalletPanel
from ui.xray_panel import XRayPanel

logger = logging.getLogger(__name__)

D15_DISCLAIMER_TEXT = (
    "معلومات إرشادية — تحقق من الجهة الرسمية قبل التقديم / "
    "Informational only — verify with the issuing authority."
)

_PREVIOUS_SYS_EXCEPTHOOK: Callable[..., Any] | None = None
_PREVIOUS_THREADING_EXCEPTHOOK: Callable[..., Any] | None = None


@dataclass
class AppData:
    """Loaded corpus, taxonomy, inverted index, trie, and wallet state."""

    docs: list[ProcedureDoc]
    docs_by_id: dict[str, ProcedureDoc]
    taxonomy: dict[str, DocTaxonomyItem]
    index: InvertedIndex
    trie: Any
    owned_doc_ids: set[str]
    wallet_path: Path
    cache_path: Path
    loaded_from_cache: bool
    index_load_seconds: float


class _WorkerSignals(QObject):
    """Qt signal carrier for background QRunnable workers."""

    finished = Signal(object)
    failed = Signal(str)


class CorpusLoadWorker(QRunnable):
    """Background worker that loads or builds the index on QThreadPool."""

    def __init__(
        self,
        *,
        corpus_dir: Path | None = None,
        taxonomy_path: Path | None = None,
        cache_path: Path | None = None,
        wallet_path: Path | None = None,
        use_stemmer: bool = True,
        force_rebuild: bool = False,
    ) -> None:
        super().__init__()
        self.setAutoDelete(True)
        self.signals = _WorkerSignals()
        self._corpus_dir = corpus_dir
        self._taxonomy_path = taxonomy_path
        self._cache_path = cache_path
        self._wallet_path = wallet_path
        self._use_stemmer = use_stemmer
        self._force_rebuild = force_rebuild

    def run(self) -> None:
        try:
            data = load_application_data(
                corpus_dir=self._corpus_dir,
                taxonomy_path=self._taxonomy_path,
                cache_path=self._cache_path,
                wallet_path=self._wallet_path,
                use_stemmer=self._use_stemmer,
                force_rebuild=self._force_rebuild,
            )
        except Exception as exc:  # pragma: no cover - defensive worker guard
            self.signals.failed.emit(f"{type(exc).__name__}: {exc}")
            return
        self.signals.finished.emit(data)


def _write_utf8_stderr(message: str) -> None:
    """Write UTF-8 text to stderr without raising UnicodeEncodeError on Windows."""
    stderr = sys.stderr
    if stderr is None:
        return
    encoded = message.encode("utf-8", errors="replace")
    buffer = getattr(stderr, "buffer", None)
    if buffer is not None:
        buffer.write(encoded)
        buffer.flush()
    else:
        stderr.write(encoded.decode("utf-8", errors="replace"))
        stderr.flush()


def install_utf8_exception_hook(log_path: Path | None = None) -> None:
    """Install UTF-8 safe sys and threading exception hooks with crash logging."""
    global _PREVIOUS_SYS_EXCEPTHOOK, _PREVIOUS_THREADING_EXCEPTHOOK

    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass

    target_log = log_path or user_data_path("crash.log")

    def _log_traceback(formatted: str) -> None:
        _write_utf8_stderr(formatted)
        try:
            target_log.parent.mkdir(parents=True, exist_ok=True)
            timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
            with target_log.open("a", encoding="utf-8") as fh:
                fh.write(f"[{timestamp}]\n{formatted}\n")
        except OSError:
            pass

    def _sys_excepthook(
        exc_type: type[BaseException],
        exc_value: BaseException,
        exc_tb: Any,
    ) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_tb)
            return
        formatted = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        _log_traceback(formatted)

    def _threading_excepthook(args: threading.ExceptHookArgs) -> None:
        if args.exc_type is KeyboardInterrupt:
            return
        formatted = "".join(
            traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback)
        )
        _log_traceback(formatted)

    if _PREVIOUS_SYS_EXCEPTHOOK is None:
        _PREVIOUS_SYS_EXCEPTHOOK = sys.excepthook
    if _PREVIOUS_THREADING_EXCEPTHOOK is None and hasattr(threading, "excepthook"):
        _PREVIOUS_THREADING_EXCEPTHOOK = threading.excepthook

    sys.excepthook = _sys_excepthook
    if hasattr(threading, "excepthook"):
        threading.excepthook = _threading_excepthook


def restore_utf8_exception_hook() -> None:
    """Restore original sys and threading exception hooks."""
    global _PREVIOUS_SYS_EXCEPTHOOK, _PREVIOUS_THREADING_EXCEPTHOOK

    if _PREVIOUS_SYS_EXCEPTHOOK is not None:
        sys.excepthook = _PREVIOUS_SYS_EXCEPTHOOK
        _PREVIOUS_SYS_EXCEPTHOOK = None
    if _PREVIOUS_THREADING_EXCEPTHOOK is not None and hasattr(threading, "excepthook"):
        threading.excepthook = _PREVIOUS_THREADING_EXCEPTHOOK
        _PREVIOUS_THREADING_EXCEPTHOOK = None


def configure_application_font(app: QApplication) -> str:
    """Register bundled Cairo-Regular.ttf and apply Cairo 10pt as default font."""
    font_path = get_resource_path("data/dictionaries/fonts/Cairo-Regular.ttf")
    family = "Cairo"
    if font_path.is_file() and font_path.stat().st_size > 0:
        font_id = QFontDatabase.addApplicationFont(str(font_path))
        if font_id != -1:
            families = QFontDatabase.applicationFontFamilies(font_id)
            if families:
                family = families[0]
    app.setFont(QFont(family, 10))
    return family


def _is_cache_compatible(
    index: InvertedIndex,
    docs: list[ProcedureDoc],
    *,
    use_stemmer: bool,
) -> bool:
    """Validate that a cached index matches the loaded corpus and stemmer mode."""
    expected_ids = {doc.doc_id for doc in docs}
    return (
        index.use_stemmer == use_stemmer
        and index.stats.num_docs == len(docs)
        and set(index.all_doc_ids()) == expected_ids
    )


def load_or_build_index(
    corpus_dir: Path | None = None,
    taxonomy_path: Path | None = None,
    cache_path: Path | None = None,
    *,
    use_stemmer: bool = True,
    force_rebuild: bool = False,
) -> InvertedIndex:
    """Load InvertedIndex from index_cache.json if valid, else build and cache it."""
    resolved_corpus = corpus_dir or get_resource_path("data/corpus")
    resolved_taxonomy = taxonomy_path or get_resource_path("data/corpus/doc_taxonomy.json")
    resolved_cache = cache_path or user_data_path("index_cache.json")

    taxonomy = load_taxonomy(resolved_taxonomy)
    docs = load_corpus(resolved_corpus)

    if not force_rebuild and resolved_cache.is_file():
        try:
            cached = load_index(resolved_cache)
            if _is_cache_compatible(cached, docs, use_stemmer=use_stemmer):
                return cached
            logger.warning("Cached index at %s is stale; rebuilding.", resolved_cache)
        except Exception as exc:
            logger.warning("Failed to load index cache (%s); rebuilding.", exc)

    index = build_index(docs, taxonomy, use_stemmer=use_stemmer)
    resolved_cache.parent.mkdir(parents=True, exist_ok=True)
    save_index(index, resolved_cache)
    return index


def load_application_data(
    corpus_dir: Path | None = None,
    taxonomy_path: Path | None = None,
    cache_path: Path | None = None,
    wallet_path: Path | None = None,
    *,
    use_stemmer: bool = True,
    force_rebuild: bool = False,
) -> AppData:
    """Load corpus, taxonomy, cached/fresh index, prefix trie, and wallet state."""
    resolved_corpus = corpus_dir or get_resource_path("data/corpus")
    resolved_taxonomy = taxonomy_path or get_resource_path("data/corpus/doc_taxonomy.json")
    resolved_cache = cache_path or user_data_path("index_cache.json")
    resolved_wallet = wallet_path or user_data_path("wallet_state.json")

    t0 = time.perf_counter()
    taxonomy = load_taxonomy(resolved_taxonomy)
    docs = load_corpus(resolved_corpus)
    docs_by_id = {doc.doc_id: doc for doc in docs}

    loaded_from_cache = False
    index: InvertedIndex | None = None
    if not force_rebuild and resolved_cache.is_file():
        try:
            candidate = load_index(resolved_cache)
            if _is_cache_compatible(candidate, docs, use_stemmer=use_stemmer):
                index = candidate
                loaded_from_cache = True
        except Exception as exc:
            logger.warning("Failed to load index cache (%s); rebuilding.", exc)

    if index is None:
        index = build_index(docs, taxonomy, use_stemmer=use_stemmer)
        resolved_cache.parent.mkdir(parents=True, exist_ok=True)
        save_index(index, resolved_cache)

    index_load_seconds = time.perf_counter() - t0
    build_trie_fn = getattr(_preprocessing, "build_trie", None)
    trie = build_trie_fn(index, docs, taxonomy) if callable(build_trie_fn) else None
    owned_doc_ids = load_wallet(resolved_wallet)

    return AppData(
        docs=docs,
        docs_by_id=docs_by_id,
        taxonomy=taxonomy,
        index=index,
        trie=trie,
        owned_doc_ids=owned_doc_ids,
        wallet_path=resolved_wallet,
        cache_path=resolved_cache,
        loaded_from_cache=loaded_from_cache,
        index_load_seconds=index_load_seconds,
    )


def _instantiate_compatible(cls: type[Any], context: dict[str, Any]) -> Any:
    """Instantiate ``cls`` passing only the keyword arguments accepted by ``__init__``."""
    sig = inspect.signature(cls.__init__)
    params = sig.parameters
    accepts_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    if accepts_var_kw:
        return cls(**context)
    kwargs = {
        name: value
        for name, value in context.items()
        if name in params and name != "self"
    }
    return cls(**kwargs)


def _invoke_if_present(target: Any, method_names: tuple[str, ...], *args: Any) -> bool:
    """Call the first available method on ``target`` matching its arity."""
    for name in method_names:
        fn = getattr(target, name, None)
        if not callable(fn):
            continue
        try:
            sig = inspect.signature(fn)
            positional = [
                p
                for p in sig.parameters.values()
                if p.kind
                in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                )
            ]
            has_varargs = any(
                p.kind == inspect.Parameter.VAR_POSITIONAL
                for p in sig.parameters.values()
            )
            if has_varargs or len(positional) >= len(args):
                fn(*args[: len(positional) if not has_varargs else len(args)])
                return True
        except Exception:
            continue
    return False


def _apply_context_to_widget(widget: Any, app_data: AppData) -> None:
    """Populate a UI view or MainWindow with loaded corpus/index/wallet state."""
    context: dict[str, Any] = {
        "index": app_data.index,
        "docs": app_data.docs,
        "docs_by_id": app_data.docs_by_id,
        "taxonomy": app_data.taxonomy,
        "trie": app_data.trie,
        "owned_doc_ids": set(app_data.owned_doc_ids),
        "wallet_path": app_data.wallet_path,
    }

    for setter_name in ("set_context", "set_data", "configure", "initialize_data"):
        setter = getattr(widget, setter_name, None)
        if callable(setter):
            sig = inspect.signature(setter)
            params = sig.parameters
            accepts_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
            kwargs = (
                context
                if accepts_var_kw
                else {k: v for k, v in context.items() if k in params}
            )
            if kwargs:
                setter(**kwargs)

    _invoke_if_present(widget, ("set_index",), app_data.index)
    _invoke_if_present(widget, ("set_docs",), app_data.docs_by_id)
    _invoke_if_present(widget, ("set_taxonomy",), app_data.taxonomy)
    if app_data.trie is not None:
        _invoke_if_present(widget, ("set_trie",), app_data.trie)
    _invoke_if_present(
        widget,
        ("set_owned_doc_ids", "on_wallet_changed", "update_wallet"),
        set(app_data.owned_doc_ids),
    )

    for attr, value in context.items():
        if hasattr(widget, attr):
            try:
                current = getattr(widget, attr)
                if current is None or attr in {"owned_doc_ids", "wallet_path"}:
                    setattr(widget, attr, value)
            except AttributeError:
                pass


def _ensure_tab_widget(window: MainWindow) -> QTabWidget:
    """Locate or create the primary QTabWidget on MainWindow."""
    for attr in ("tab_widget", "tabs", "workspace_tabs"):
        candidate = getattr(window, attr, None)
        if isinstance(candidate, QTabWidget):
            return candidate
    found = window.findChild(QTabWidget)
    if found is not None:
        return found
    tabs = QTabWidget(window)
    window.setCentralWidget(tabs)
    return tabs


def _ensure_d15_footer(window: MainWindow) -> None:
    """Guarantee the bilingual D15 disclaimer is visible in MainWindow's footer."""
    for label in window.findChildren(QLabel):
        if "تحقق من الجهة الرسمية" in label.text() or "Informational only" in label.text():
            return
    status_bar = window.statusBar()
    if status_bar is not None:
        if D15_DISCLAIMER_TEXT not in status_bar.currentMessage():
            footer_label = QLabel(D15_DISCLAIMER_TEXT, window)
            footer_label.setObjectName("d15DisclaimerLabel")
            footer_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            status_bar.addPermanentWidget(footer_label, 1)


def wire_main_window(window: MainWindow, app_data: AppData) -> MainWindow:
    """Attach and synchronize all four tabs on MainWindow via wallet_changed."""
    context: dict[str, Any] = {
        "index": app_data.index,
        "docs": app_data.docs,
        "docs_by_id": app_data.docs_by_id,
        "taxonomy": app_data.taxonomy,
        "trie": app_data.trie,
        "owned_doc_ids": set(app_data.owned_doc_ids),
        "wallet_path": app_data.wallet_path,
        "parent": window,
    }

    search_view = getattr(window, "search_view", None) or window.findChild(SearchView)
    if search_view is None:
        search_view = _instantiate_compatible(SearchView, context)

    wallet_panel = getattr(window, "wallet_panel", None) or window.findChild(WalletPanel)
    if wallet_panel is None:
        wallet_panel = _instantiate_compatible(WalletPanel, context)

    prerequisite_view = (
        getattr(window, "prerequisite_view", None)
        or window.findChild(PrerequisiteView)
    )
    if prerequisite_view is None:
        prerequisite_view = _instantiate_compatible(PrerequisiteView, context)

    xray_panel = getattr(window, "xray_panel", None) or window.findChild(XRayPanel)
    if xray_panel is None:
        xray_panel = _instantiate_compatible(XRayPanel, context)

    window.search_view = search_view  # type: ignore[attr-defined]
    window.wallet_panel = wallet_panel  # type: ignore[attr-defined]
    window.prerequisite_view = prerequisite_view  # type: ignore[attr-defined]
    window.xray_panel = xray_panel  # type: ignore[attr-defined]

    tabs = _ensure_tab_widget(window)
    ordered_tabs: list[tuple[QWidget, str]] = [
        (search_view, "البحث / Search"),
        (wallet_panel, "محفظتي / My Wallet"),
        (prerequisite_view, "المتطلبات / Prerequisites"),
        (xray_panel, "فحص الاسترجاع / IR X-Ray"),
    ]
    existing_widgets = {tabs.widget(i) for i in range(tabs.count())}
    if not all(widget in existing_widgets for widget, _ in ordered_tabs):
        tabs.clear()
        for widget, label in ordered_tabs:
            tabs.addTab(widget, label)

    _apply_context_to_widget(window, app_data)
    for widget, _ in ordered_tabs:
        _apply_context_to_widget(widget, app_data)

    # Synchronize all four tabs whenever wallet ownership changes.
    sync_state = {"active": False}

    def _resolve_owned_set(payload: Any) -> set[str]:
        if isinstance(payload, (set, frozenset, list, tuple)):
            return {str(item) for item in payload}
        owned_attr = getattr(wallet_panel, "owned_doc_ids", None)
        if isinstance(owned_attr, (set, frozenset, list, tuple)):
            return {str(item) for item in owned_attr}
        getter = getattr(wallet_panel, "get_owned_doc_ids", None)
        if callable(getter):
            return {str(item) for item in getter()}
        return load_wallet(app_data.wallet_path)

    def _on_wallet_changed(*args: Any, source: str = "wallet_panel") -> None:
        if sync_state["active"]:
            return
        sync_state["active"] = True
        try:
            payload = args[0] if args else None
            owned_set = _resolve_owned_set(payload)
            app_data.owned_doc_ids = set(owned_set)

            for tab_widget in (search_view, wallet_panel, prerequisite_view, xray_panel):
                if source == "wallet_panel" and tab_widget is wallet_panel:
                    continue
                if hasattr(tab_widget, "owned_doc_ids"):
                    try:
                        setattr(tab_widget, "owned_doc_ids", set(owned_set))
                    except AttributeError:
                        pass
                _invoke_if_present(
                    tab_widget,
                    ("on_wallet_changed", "set_owned_doc_ids", "update_wallet"),
                    set(owned_set),
                )
                _invoke_if_present(tab_widget, ("refresh", "refresh_results"))

            window_signal = getattr(window, "wallet_changed", None)
            if source != "window" and window_signal is not None and hasattr(window_signal, "emit"):
                try:
                    window_signal.emit(set(owned_set))
                except TypeError:
                    window_signal.emit()
        finally:
            sync_state["active"] = False

    panel_wallet_signal = getattr(wallet_panel, "wallet_changed", None)
    if panel_wallet_signal is not None and hasattr(panel_wallet_signal, "connect"):
        panel_wallet_signal.connect(
            lambda *a: _on_wallet_changed(*a, source="wallet_panel")
        )

    window_wallet_signal = getattr(window, "wallet_changed", None)
    if window_wallet_signal is not None and hasattr(window_wallet_signal, "connect"):
        window_wallet_signal.connect(
            lambda *a: _on_wallet_changed(*a, source="window")
        )

    # Forward procedure selection from SearchView to PrerequisiteView when emitted.
    def _open_prerequisites_for(proc_or_id: Any) -> None:
        proc = (
            proc_or_id
            if isinstance(proc_or_id, ProcedureDoc)
            else app_data.docs_by_id.get(str(proc_or_id))
        )
        if proc is None:
            return
        _invoke_if_present(
            prerequisite_view,
            ("set_procedure", "load_procedure", "show_procedure", "inspect_procedure"),
            proc,
        )
        tabs.setCurrentWidget(prerequisite_view)

    for sig_name in (
        "procedure_selected",
        "prerequisite_requested",
        "open_prerequisites",
        "view_prerequisites",
    ):
        sig = getattr(search_view, sig_name, None)
        if sig is not None and hasattr(sig, "connect"):
            sig.connect(_open_prerequisites_for)

    _ensure_d15_footer(window)
    window.app_data = app_data  # type: ignore[attr-defined]
    return window


def create_app_window(
    app: QApplication,
    *,
    corpus_dir: Path | None = None,
    taxonomy_path: Path | None = None,
    cache_path: Path | None = None,
    wallet_path: Path | None = None,
    use_stemmer: bool = True,
    async_load: bool = False,
) -> MainWindow:
    """Create and wire the MaslahaFinder MainWindow with cached/fresh index data."""
    configure_application_font(app)
    window = _instantiate_compatible(MainWindow, {})

    if async_load:
        worker = CorpusLoadWorker(
            corpus_dir=corpus_dir,
            taxonomy_path=taxonomy_path,
            cache_path=cache_path,
            wallet_path=wallet_path,
            use_stemmer=use_stemmer,
        )
        worker.signals.finished.connect(
            lambda data: wire_main_window(window, data)
        )
        worker.signals.failed.connect(
            lambda err: _write_utf8_stderr(f"Index load failed: {err}\n")
        )
        QThreadPool.globalInstance().start(worker)
        return window

    app_data = load_application_data(
        corpus_dir=corpus_dir,
        taxonomy_path=taxonomy_path,
        cache_path=cache_path,
        wallet_path=wallet_path,
        use_stemmer=use_stemmer,
    )
    return wire_main_window(window, app_data)


def main(argv: list[str] | None = None) -> int:
    """Application entry point."""
    install_utf8_exception_hook()
    app = QApplication.instance()
    if not isinstance(app, QApplication):
        app = QApplication(argv if argv is not None else sys.argv)
    window = create_app_window(app)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())