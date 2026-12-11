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
from retrieval.engine import SearchFilters, trace_refine_with_feedback, trace_run_query
from retrieval.wallet_ranker import load_wallet
from ui.main_window import MainWindow, load_cairo_font
from ui.prerequisite_view import PrerequisiteView
from ui.search_view import SearchView
from ui.wallet_panel import WalletPanel
from ui.xray_panel import XRayPanel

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
    owned_doc_ids = load_wallet(resolved_wallet_path)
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
    xray_panel = XRayPanel(
        index=index,
        docs=docs,
        taxonomy=taxonomy,
        runner=window.run_async,
    )

    # Mount all 4 tabs through MainWindow.set_tab_widget so _tab_widgets,
    # show_wallet_tab(), show_prerequisites_tab(), and wallet_badge_button stay in sync.
    window.set_tab_widget("search", search_view, "البحث الذكي", "Smart Search")
    window.set_tab_widget("wallet", wallet_panel, "محفظة المستندات", "My Documents Wallet")
    window.set_tab_widget(
        "prerequisites",
        prerequisite_view,
        "شجرة المتطلبات والتفاصيل",
        "Prerequisites & Details",
    )
    window.set_tab_widget("xray", xray_panel, "مختبر التحليل (IR X-Ray)", "IR X-Ray Inspector")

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

    # Live synchronization into IR X-Ray on Search completion
    def _on_search_completed(
        query: str,
        model: str,
        results: list[SearchResult],
        filters: SearchFilters | None,
        beta: float,
    ) -> None:
        xray_panel.set_search_results(results, model=model, query=query)
        if query.strip():
            trace_iter = trace_run_query(
                query,
                index,
                docs_by_id,
                model=model,  # type: ignore[arg-type]
                owned_doc_ids=search_view.owned_doc_ids,
                beta=beta,
                filters=filters,
                use_stemmer=index.use_stemmer,
            )
            xray_panel.load_trace(trace_iter, label=f"{model.upper()}: {query}")

    search_view.search_completed.connect(_on_search_completed)

    # Live synchronization into IR X-Ray on Rocchio relevance feedback
    def _on_rocchio_completed(
        query: str,
        results: list[SearchResult],
        delta_map: dict[str, tuple[float, float]],
        relevant_ids: list[str],
        non_relevant_ids: list[str],
    ) -> None:
        xray_panel.set_search_results(results, model="tfidf", query=query)
        xray_panel.set_rocchio_delta(delta_map)
        if query.strip():
            trace_iter = trace_refine_with_feedback(
                query,
                index,
                docs_by_id,
                relevant_ids,
                non_relevant_ids,
                use_stemmer=index.use_stemmer,
            )
            xray_panel.load_trace(trace_iter, label=f"Rocchio: {query}")

    search_view.rocchio_completed.connect(_on_rocchio_completed)

    # Pre-populate PrerequisiteView with an initial multi-document procedure so it is
    # immediately informative even before a user clicks a card.
    if docs:
        default_proc = next((d for d in docs if d.required_doc_ids), docs[0])
        prerequisite_view.set_procedure(default_proc)

    # Apply unified language across all mounted tabs
    window.retranslate_ui(window.current_language)

    return {
        "search": search_view,
        "wallet": wallet_panel,
        "prerequisites": prerequisite_view,
        "xray": xray_panel,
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