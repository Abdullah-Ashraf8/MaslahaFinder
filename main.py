"""Application entry point and cross-tab wiring for MaslahaFinder."""

from __future__ import annotations

import sys
import traceback
from pathlib import Path
from typing import Any

from PySide6.QtWidgets import QApplication, QWidget

from core.indexer import build_index, load_index, save_index
from core.ingestion import load_corpus, load_taxonomy
from core.models import DocTaxonomyItem, InvertedIndexProtocol, ProcedureDoc, SearchResult
from core.paths import get_resource_path, user_data_path
from core.preprocessing import build_trie
from retrieval.engine import (
    SearchFilters,
    run_query,
    trace_refine_with_feedback,
    trace_run_query,
)
from retrieval.wallet_ranker import load_wallet
from ui.main_window import MainWindow, load_cairo_font
from ui.prerequisite_view import PrerequisiteView
from ui.search_view import SearchView
from ui.wallet_panel import WalletPanel
__all__ = [
    "install_utf8_exception_hook",
    "load_or_build_index",
    "wire_main_window",
    "main",
]


def install_utf8_exception_hook() -> None:
    """Install a UTF-8 safe sys.excepthook so Arabic tracebacks never fail."""

    def _excepthook(exc_type: Any, exc_value: BaseException, exc_tb: Any) -> None:
        formatted = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        try:
            sys.stderr.buffer.write(formatted.encode("utf-8", errors="replace"))
            sys.stderr.buffer.flush()
        except Exception:
            sys.stderr.write(formatted)

    sys.excepthook = _excepthook


def load_or_build_index(
    corpus_dir: Path | None = None,
    cache_path: Path | None = None,
    *,
    use_stemmer: bool = True,
) -> tuple[InvertedIndexProtocol, list[ProcedureDoc], dict[str, DocTaxonomyItem]]:
    """Load corpus + taxonomy and restore the inverted index from UTF-8 cache (< 1 s)."""
    resolved_corpus = corpus_dir or get_resource_path("data/corpus")
    resolved_taxonomy = resolved_corpus / "doc_taxonomy.json"
    resolved_cache = cache_path or user_data_path("index_cache.json")

    docs = load_corpus(resolved_corpus)
    taxonomy = load_taxonomy(resolved_taxonomy)

    index: InvertedIndexProtocol | None = None
    if resolved_cache.exists():
        try:
            cached = load_index(resolved_cache)
            if cached.stats.num_docs == len(docs) and cached.use_stemmer == use_stemmer:
                index = cached
        except Exception:
            index = None

    if index is None:
        index = build_index(docs, taxonomy, use_stemmer=use_stemmer)
        try:
            save_index(index, resolved_cache)
        except Exception:
            pass

    return index, docs, taxonomy


def wire_main_window(
    window: MainWindow,
    index: InvertedIndexProtocol,
    docs: list[ProcedureDoc],
    taxonomy: dict[str, DocTaxonomyItem],
    wallet_path: Path | None = None,
) -> dict[str, QWidget]:
    """Instantiate, mount, and synchronize all four functional views on ``window``."""
    docs_by_id: dict[str, ProcedureDoc] = {doc.doc_id: doc for doc in docs}
    resolved_wallet_path = wallet_path or user_data_path("wallet_state.json")
    try:
        owned_doc_ids = set(load_wallet(resolved_wallet_path))
    except Exception:
        owned_doc_ids = set()
    trie = build_trie(index, docs, taxonomy)

    search_view = SearchView(
        index=index,
        docs=docs,
        taxonomy=taxonomy,
        trie=trie,
        owned_doc_ids=owned_doc_ids,
        runner=window.run_async,
    )
    wallet_panel = WalletPanel(
        taxonomy=taxonomy,
        owned_doc_ids=owned_doc_ids,
        wallet_path=resolved_wallet_path,
    )
    prerequisite_view = PrerequisiteView(
        docs_by_id=docs_by_id,
        taxonomy=taxonomy,
        owned_doc_ids=owned_doc_ids,
    )

    window.set_tab_widget("search", search_view, "البحث الذكي", "Smart Search")
    window.set_tab_widget("wallet", wallet_panel, "محفظة المستندات", "My Documents Wallet")
    window.set_tab_widget(
        "prerequisites",
        prerequisite_view,
        "شجرة المتطلبات والتفاصيل",
        "Prerequisites & Details",
    )
    
    # Sync initial wallet count in header badge
    window.update_wallet_count(owned_doc_ids)

    # Cross-view signal wiring: Wallet -> Header, SearchView, PrerequisiteView
    def _on_wallet_updated(updated_ids: set[str]) -> None:
        owned_copy = set(updated_ids)
        window.on_wallet_changed(owned_copy)
        search_view.set_owned_doc_ids(owned_copy)
        prerequisite_view.set_owned_doc_ids(owned_copy)

    wallet_panel.wallet_changed.connect(_on_wallet_updated)

    # Cross-view signal wiring: SearchView procedure card -> PrerequisiteView + Tab switch
    def _on_procedure_chosen(procedure: ProcedureDoc | str) -> None:
        proc_obj = (
            procedure
            if isinstance(procedure, ProcedureDoc)
            else docs_by_id.get(str(procedure))
        )
        if proc_obj is not None:
            prerequisite_view.set_procedure(proc_obj)
            window.on_procedure_selected(proc_obj)

    search_view.procedure_selected.connect(_on_procedure_chosen)


    # Apply unified language across all mounted tabs
    window.retranslate_ui(window.current_language)

    return {
        "search": search_view,
        "wallet": wallet_panel,
        "prerequisites": prerequisite_view,
    }


def main(argv: list[str] | None = None) -> int:
    """Bootstrap QApplication, load index cache, wire MainWindow, and enter event loop."""
    install_utf8_exception_hook()
    app = QApplication(argv if argv is not None else sys.argv)
    app.setApplicationName("MaslahaFinder")
    app.setFont(load_cairo_font(10))

    index, docs, taxonomy = load_or_build_index()
    window = MainWindow()
    wire_main_window(window, index, docs, taxonomy)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())