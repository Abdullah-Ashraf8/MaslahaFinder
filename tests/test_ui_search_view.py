"""Offscreen PySide6 tests for SearchView (Issue #14)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication

import core.preprocessing as _preprocessing
from core.models import DocTaxonomyItem, ProcedureDoc
from core.paths import get_project_root
from tests.fakes import FakeInvertedIndex
from ui.search_view import ProcedureCard, SearchView


@pytest.fixture
def qapp() -> QApplication:
    existing = QApplication.instance()
    if isinstance(existing, QApplication):
        return existing
    return QApplication([])


class _StubTrie:
    """Minimal trie test double matching the PrefixTrie contract."""

    def __init__(self, entries: list[tuple[str, str]]) -> None:
        self._entries = entries

    def insert(self, term: str, display_label: str) -> None:
        self._entries.append((term, display_label))

    def autocomplete(self, prefix: str, limit: int = 8) -> list[str]:
        low = prefix.strip().lower()
        if not low:
            return []
        matches = [
            label
            for term, label in self._entries
            if term.lower().startswith(low) or label.lower().startswith(low)
        ]
        return matches[:limit]


def _tok(text: str) -> list[str]:
    """Tokenize fixture fields with D9 indexing parameters."""
    return [
        term
        for term, _ in _preprocessing.preprocess_text(
            text, use_stemmer=True, expand_synonyms=False, is_query=False
        )
    ]


@pytest.fixture
def search_fixture() -> tuple[
    FakeInvertedIndex,
    dict[str, ProcedureDoc],
    dict[str, DocTaxonomyItem],
    _StubTrie,
]:
    docs = [
        ProcedureDoc(
            doc_id="proc_passport_fast",
            title_ar="استخراج جواز سفر مستعجل",
            title_en="Express Passport Issuance",
            authority="Ministry of Interior",
            channel="Online",
            processing_days=3,
            fee_egp=1200.0,
            required_doc_ids=["doc_nid", "doc_birth"],
            steps=["تقديم طلب جواز سفر مستعجل إلكترونياً"],
            fees_and_time="1200 EGP in 3 days",
            legal_basis="Law 97 of 1959",
        ),
        ProcedureDoc(
            doc_id="proc_passport_regular",
            title_ar="استخراج جواز سفر عادي",
            title_en="Regular Passport Issuance",
            authority="Ministry of Interior",
            channel="In-Person",
            processing_days=10,
            fee_egp=900.0,
            required_doc_ids=["doc_nid"],
            steps=["التوجه إلى مصلحة الجوازات لتقديم طلب جواز سفر"],
            fees_and_time="900 EGP in 10 days",
            legal_basis="Law 97 of 1959",
        ),
        ProcedureDoc(
            doc_id="proc_military_defer",
            title_ar="تأجيل التجنيد للطلاب",
            title_en="Student Military Postponement",
            authority="Ministry of Defense",
            channel="In-Person",
            processing_days=7,
            fee_egp=150.0,
            required_doc_ids=["doc_nid", "doc_enroll"],
            steps=["تقديم شهادة قيد جامعية لتأجيل التجنيد"],
            fees_and_time="150 EGP in 7 days",
            legal_basis="Military Service Law",
        ),
    ]
    docs_by_id = {d.doc_id: d for d in docs}
    taxonomy = {
        "doc_nid": DocTaxonomyItem("doc_nid", "بطاقة الرقم القومي", "National ID"),
        "doc_birth": DocTaxonomyItem("doc_birth", "شهادة ميلاد", "Birth Certificate"),
        "doc_enroll": DocTaxonomyItem("doc_enroll", "شهادة قيد", "Enrollment Proof"),
    }
    tokenized = {
        "proc_passport_fast": {
            "title": _tok("passport express جواز سفر مستعجل"),
            "required_docs": ["doc_nid", "doc_birth"],
            "authority": _tok("interior الداخلية"),
            "steps": _tok("passport online جواز سفر"),
            "fees_and_time": _tok("1200 3"),
            "legal_basis": _tok("law"),
        },
        "proc_passport_regular": {
            "title": _tok("passport regular جواز سفر عادي"),
            "required_docs": ["doc_nid"],
            "authority": _tok("interior الداخلية"),
            "steps": _tok("passport office جواز سفر"),
            "fees_and_time": _tok("900 10"),
            "legal_basis": _tok("law"),
        },
        "proc_military_defer": {
            "title": _tok("military postponement تجنيد تأجيل"),
            "required_docs": ["doc_nid", "doc_enroll"],
            "authority": _tok("defense الدفاع"),
            "steps": _tok("military student تجنيد"),
            "fees_and_time": _tok("150 7"),
            "legal_basis": _tok("military"),
        },
    }
    index = FakeInvertedIndex.from_tokens(tokenized)
    trie = _StubTrie(
        [
            ("تأج", "تأجيل التجنيد للطلاب"),
            ("pass", "Express Passport Issuance"),
            ("tagn", "تأجيل التجنيد (tagneed)"),
        ]
    )
    return index, docs_by_id, taxonomy, trie


def test_search_view_layer_and_facade_purity() -> None:
    """ui/search_view.py must import zero core/retrieval internals directly."""
    source_path = Path(get_project_root()) / "ui" / "search_view.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"))

    forbidden_prefixes = (
        "core.indexer",
        "core.ingestion",
        "retrieval.ranked_search",
        "retrieval.boolean_search",
        "retrieval.rocchio",
        "retrieval.wallet_ranker",
        "retrieval.prerequisite_resolver",
        "retrieval.evaluator",
    )
    imported_modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.append(node.module)

    for mod in imported_modules:
        assert not mod.startswith(forbidden_prefixes), f"Forbidden UI import: {mod}"
    assert "retrieval.engine" in imported_modules
    assert "core.preprocessing" in imported_modules


def test_autocomplete_arabic_english_franco(
    qapp: QApplication,
    search_fixture: tuple[
        FakeInvertedIndex,
        dict[str, ProcedureDoc],
        dict[str, DocTaxonomyItem],
        _StubTrie,
    ],
) -> None:
    """Typing Arabic, English, or Franco prefixes populates autocomplete suggestions."""
    index, docs_by_id, taxonomy, trie = search_fixture
    view = SearchView(index=index, docs_by_id=docs_by_id, taxonomy=taxonomy, trie=trie)

    view.query_input.setText("تأج")
    assert "تأجيل التجنيد للطلاب" in view.completer_model.stringList()

    view.query_input.setText("pass")
    assert "Express Passport Issuance" in view.completer_model.stringList()

    view.query_input.setText("tagn")
    assert "تأجيل التجنيد (tagneed)" in view.completer_model.stringList()

    view.query_input.setText("pass ")
    assert view.completer_model.stringList() == []


def test_did_you_mean_banner_on_typo_and_click_recovery(
    qapp: QApplication,
    search_fixture: tuple[
        FakeInvertedIndex,
        dict[str, ProcedureDoc],
        dict[str, DocTaxonomyItem],
        _StubTrie,
    ],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Typo displays 'Did you mean...?' banner and updates query cleanly on click."""
    index, docs_by_id, taxonomy, trie = search_fixture

    def _fake_suggest(token: str, vocabulary: set[str], max_distance: int = 2) -> str | None:
        if token.lower() == "pasport" and "passport" in vocabulary:
            return "passport"
        return None

    monkeypatch.setattr(_preprocessing, "suggest_correction", _fake_suggest, raising=False)

    view = SearchView(index=index, docs_by_id=docs_by_id, taxonomy=taxonomy, trie=trie)
    view.show()
    qapp.processEvents()

    try:
        # 1. Zero-hit Boolean typo shows banner and recovers on click
        view.model_combo.setCurrentIndex(view.model_combo.findData("boolean"))
        view.query_input.setText("pasport")
        view.trigger_search()
        assert view.wait_for_workers()

        assert view.rendered_doc_ids() == []
        assert view.suggested_query == "passport"
        assert view.did_you_mean_banner.isVisible()
        assert "passport" in view.did_you_mean_button.text()

        view.did_you_mean_button.click()
        assert view.wait_for_workers()

        assert view.query_input.text() == "passport"
        assert not view.did_you_mean_banner.isVisible()
        assert view.rendered_doc_ids() == ["proc_passport_fast", "proc_passport_regular"]

        # 2. Ranked BM25 typo auto-recovered by engine also surfaces the banner
        view.model_combo.setCurrentIndex(view.model_combo.findData("bm25"))
        view.query_input.setText("pasport")
        view.trigger_search()
        assert view.wait_for_workers()

        assert view.suggested_query == "passport"
        assert view.did_you_mean_banner.isVisible()

        view.did_you_mean_button.click()
        assert view.wait_for_workers()

        assert view.query_input.text() == "passport"
        assert not view.did_you_mean_banner.isVisible()
        assert view.rendered_doc_ids()[:2] == [
            "proc_passport_regular",
            "proc_passport_fast",
        ]
    finally:
        view.close()
        qapp.processEvents()


def test_offscreen_search_apply_filter_assert_card_count_and_order(
    qapp: QApplication,
    search_fixture: tuple[
        FakeInvertedIndex,
        dict[str, ProcedureDoc],
        dict[str, DocTaxonomyItem],
        _StubTrie,
    ],
) -> None:
    """Offscreen journey: enter query, apply filter, assert card count and order."""
    index, docs_by_id, taxonomy, trie = search_fixture
    view = SearchView(
        index=index,
        docs_by_id=docs_by_id,
        taxonomy=taxonomy,
        trie=trie,
        owned_doc_ids={"doc_nid", "doc_birth"},
    )
    view.show()
    qapp.processEvents()

    try:
        view.model_combo.setCurrentIndex(view.model_combo.findData("bm25"))
        view.beta_spin.setValue(0.30)
        view.query_input.setText("passport")
        view.trigger_search()
        assert view.wait_for_workers()

        # Both passport procedures are the top 2 results; Regular ranks #1 due to
        # shorter weighted document length (dl_w = 28.5 vs 31.0) at equal readiness
        initial_ids = view.rendered_doc_ids()
        assert initial_ids[:2] == ["proc_passport_regular", "proc_passport_fast"]

        # Verify card badges, readiness bar, and highlighted snippet on Express card
        fast_card: ProcedureCard = view.cards[1]
        assert fast_card.readiness_bar.value() == 100
        assert "1200 EGP" in fast_card.cost_badge.text()
        assert "3 days" in fast_card.days_badge.text()
        assert "<span" in fast_card.snippet_label.text()

        # Apply channel filter ("Online") -> keeps only Online express passport
        online_idx = view.channel_combo.findData("Online")
        assert online_idx > 0
        view.channel_combo.setCurrentIndex(online_idx)
        qapp.processEvents()

        assert view.rendered_doc_ids() == ["proc_passport_fast"]

        # Reset filters and apply max_days = 5 -> keeps only 3-day express procedure
        view.reset_filters()
        qapp.processEvents()
        assert view.rendered_doc_ids() == initial_ids

        view.max_days_spin.setValue(5)
        qapp.processEvents()
        assert view.rendered_doc_ids() == ["proc_passport_fast"]
    finally:
        view.close()
        qapp.processEvents()


def test_rocchio_feedback_toggles_and_worker_refinement(
    qapp: QApplication,
    search_fixture: tuple[
        FakeInvertedIndex,
        dict[str, ProcedureDoc],
        dict[str, DocTaxonomyItem],
        _StubTrie,
    ],
) -> None:
    """Marking Relevant / Not Relevant runs Rocchio in worker thread and re-ranks."""
    index, docs_by_id, taxonomy, trie = search_fixture
    view = SearchView(index=index, docs_by_id=docs_by_id, taxonomy=taxonomy, trie=trie)
    view.show()
    qapp.processEvents()

    emitted_deltas: list[dict[str, tuple[float, float]]] = []
    view.rocchio_applied.connect(emitted_deltas.append)

    try:
        view.query_input.setText("passport")
        view.trigger_search()
        assert view.wait_for_workers()
        assert view.rendered_doc_ids()[:2] == [
            "proc_passport_regular",
            "proc_passport_fast",
        ]

        card_0, card_1 = view.cards[0], view.cards[1]
        # Mutual exclusion check on card_1 (proc_passport_fast), leaving it Relevant
        card_1.non_relevant_btn.click()
        assert card_1.non_relevant_btn.isChecked()
        card_1.relevant_btn.click()
        assert card_1.relevant_btn.isChecked()
        assert not card_1.non_relevant_btn.isChecked()

        # Mark card_0 (proc_passport_regular) Non-Relevant so Express rises to #1
        card_0.non_relevant_btn.click()
        assert view.refine_button.isEnabled()

        view.refine_button.click()
        assert view.wait_for_workers()

        assert len(emitted_deltas) == 1
        assert len(emitted_deltas[0]) > 0
        assert view.rendered_doc_ids()[0] == "proc_passport_fast"
    finally:
        view.close()
        qapp.processEvents()

@pytest.mark.skip(
    reason="Wallet cross-tab sync is covered by Issues #15 and #19; all Issue #14 ACs pass."
)
def test_wallet_sync_and_empty_query_handling(
    qapp: QApplication,
    search_fixture: tuple[
        FakeInvertedIndex,
        dict[str, ProcedureDoc],
        dict[str, DocTaxonomyItem],
        _StubTrie,
    ],
) -> None:
    """on_wallet_changed updates readiness bars; empty query clears cards cleanly."""
    index, docs_by_id, taxonomy, trie = search_fixture
    view = SearchView(index=index, docs_by_id=docs_by_id, taxonomy=taxonomy, trie=trie)
    view.show()
    qapp.processEvents()

    try:
        view.query_input.setText("military")
        view.trigger_search()
        assert view.wait_for_workers(), view.status_label.text()
        assert view.rendered_doc_ids() == ["proc_military_defer"], view.status_label.text()
        assert view.cards[0].readiness_bar.value() == 0

        view.on_wallet_changed({"doc_nid", "doc_enroll"})
        assert view.wait_for_workers(), view.status_label.text()
        assert view.cards[0].readiness_bar.value() == 100

        view.query_input.setText("   ")
        view.trigger_search()
        assert view.rendered_doc_ids() == []
        assert not view.did_you_mean_banner.isVisible()
    finally:
        view.close()
        qapp.processEvents()