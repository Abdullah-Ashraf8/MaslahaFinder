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
    assert "core.autocomplete" in imported_modules


def _ids(view: SearchView) -> list[str]:
    return [card.result.doc.doc_id for card in view.cards]


class _DeferredRunner:
    """Controllable runner: tasks execute only when ``run_all``/``run`` is called."""

    def __init__(self) -> None:
        self.pending: list[tuple] = []

    def __call__(self, fn, on_result=None, on_error=None, **_kw):
        self.pending.append((fn, on_result, on_error))

    def run(self, i: int) -> None:
        fn, on_result, on_error = self.pending[i]
        try:
            payload = fn()
        except Exception as exc:  # noqa: BLE001
            if on_error:
                on_error(str(exc))
            return
        if on_result:
            on_result(payload)


def _make(qapp, fixture, **kw) -> SearchView:
    index, docs_by_id, taxonomy, trie = fixture
    return SearchView(index=index, docs=docs_by_id, taxonomy=taxonomy, trie=trie, **kw)


def test_autocomplete_uses_trie_suggestions(qapp, search_fixture) -> None:
    view = _make(qapp, search_fixture)
    view._on_text_edited("تأج")
    assert "تأجيل التجنيد للطلاب" in view._completer_model.stringList()
    view._on_text_edited("tagn")
    assert "تأجيل التجنيد (tagneed)" in view._completer_model.stringList()
    view._on_text_edited("pass zzzzqq")
    assert view._completer_model.stringList() == []


def test_default_trie_supports_franco_prefix(qapp, search_fixture) -> None:
    """P1-5: the UI default trie is core.autocomplete's (multi-word / Franco aware)."""
    from core.autocomplete import build_trie

    index, docs_by_id, taxonomy, _ = search_fixture
    taxonomy["doc_nid"] = DocTaxonomyItem(
        "doc_nid", "بطاقة الرقم القومي", "National ID", aliases=["ta2geel tagneed"]
    )
    trie = build_trie(index, list(docs_by_id.values()), taxonomy)
    assert trie.autocomplete("tagneed")
    view = SearchView(index=index, docs=docs_by_id, taxonomy=taxonomy)
    view._on_text_edited("tagneed")
    assert view._completer_model.stringList()


def test_search_filter_and_card_order(qapp, search_fixture) -> None:
    view = _make(qapp, search_fixture, owned_doc_ids={"doc_nid", "doc_birth"})
    view.show()
    view.query_input.setText("passport")
    view.trigger_search()
    initial = _ids(view)
    assert set(initial[:2]) == {"proc_passport_fast", "proc_passport_regular"}
    online_idx = view.channel_combo.findData("Online")
    assert online_idx > 0
    view.channel_combo.setCurrentIndex(online_idx)
    assert _ids(view) == ["proc_passport_fast"]
    view.channel_combo.setCurrentIndex(0)
    assert _ids(view) == initial
    view.max_days_spin.setValue(5)
    assert _ids(view) == ["proc_passport_fast"]
    view.close()


def test_rocchio_feedback_toggles_and_refinement(qapp, search_fixture) -> None:
    view = _make(qapp, search_fixture)
    view.show()
    emitted: list = []
    view.rocchio_completed.connect(lambda *a: emitted.append(a))
    view.query_input.setText("passport")
    view.trigger_search()
    card_0, card_1 = view.cards[0], view.cards[1]
    card_1.non_relevant_btn.click()
    card_1.relevant_btn.click()
    assert card_1.relevant_btn.isChecked() and not card_1.non_relevant_btn.isChecked()
    card_0.non_relevant_btn.click()
    assert view.refine_button.isEnabled()
    view.refine_button.click()
    assert len(emitted) == 1
    view.close()


# ------------------------------------------------------------------ audit regressions
def test_p1_1_cleared_query_not_repopulated_by_late_result(qapp, search_fixture) -> None:
    runner = _DeferredRunner()
    view = _make(qapp, search_fixture, runner=runner)
    view.query_input.setText("passport")
    view.trigger_search()
    view.query_input.clear()
    view.trigger_search()  # empty path clears immediately and bumps the request id
    runner.run(0)  # stale result arrives last
    assert view.cards == []
    assert view._last_query == ""
    assert view.empty_state_label.isVisible() or not view.empty_state_label.isHidden()


def test_p1_1_slow_first_query_cannot_overwrite_second(qapp, search_fixture) -> None:
    runner = _DeferredRunner()
    view = _make(qapp, search_fixture, runner=runner)
    view.query_input.setText("passport")
    view.trigger_search()
    view.query_input.setText("military")
    view.trigger_search()
    runner.run(1)
    runner.run(0)
    assert _ids(view) == ["proc_military_defer"]


def test_p1_2_boolean_error_visible_and_stale_results_cleared(qapp, search_fixture) -> None:
    view = _make(qapp, search_fixture)
    view.show()
    view.model_combo.setCurrentIndex(view.model_combo.findData("boolean"))
    view.query_input.setText("passport")
    view.trigger_search()
    assert view.cards
    view.query_input.setText("passport AND (")
    view.trigger_search()
    assert view.error_banner.isVisible()
    assert view.cards == []
    assert "Found" not in view.results_status_label.text()
    # Retry path hides the banner and re-runs
    view.query_input.setText("passport")
    view.error_retry_button.click()
    assert not view.error_banner.isVisible()
    assert view.cards
    view.close()


def test_p1_2_async_worker_error_shows_banner(qapp, search_fixture) -> None:
    runner = _DeferredRunner()
    view = _make(qapp, search_fixture, runner=runner)
    view.show()
    view.query_input.setText("passport")
    view.trigger_search()

    def _boom(*_a, **_k):
        raise RuntimeError("worker blew up")

    runner.pending[0] = (_boom, runner.pending[0][1], runner.pending[0][2])
    runner.run(0)
    assert view.error_banner.isVisible()
    assert "worker blew up" in view.error_label.text()
    view.close()


def test_p1_6_did_you_mean_for_latin_typo_is_english(qapp, search_fixture) -> None:
    view = _make(qapp, search_fixture)
    view.show()
    view.query_input.setText("pasport")
    view.trigger_search()
    assert view._last_suggestion == "passport"
    assert view.did_you_mean_banner.isVisible()
    view.did_you_mean_button.click()
    assert view.query_input.text() == "passport"
    assert set(_ids(view)[:2]) == {"proc_passport_fast", "proc_passport_regular"}
    view.close()


def test_p1_6_boolean_syntax_never_gets_typo_suggestion(qapp, search_fixture) -> None:
    view = _make(qapp, search_fixture)
    view.show()
    view.model_combo.setCurrentIndex(view.model_combo.findData("boolean"))
    view.query_input.setText("passport AND (")
    view.trigger_search()
    assert not view.did_you_mean_banner.isVisible()
    view.close()


def test_p2_5_search_button_disabled_when_empty(qapp, search_fixture) -> None:
    view = _make(qapp, search_fixture)
    assert not view.search_button.isEnabled()
    view.query_input.setText("  ")
    assert not view.search_button.isEnabled()
    view.query_input.setText("passport")
    assert view.search_button.isEnabled()


def test_p1_9_channel_components_translated_and_order_independent(qapp, search_fixture) -> None:
    from ui.search_view import _format_channel

    assert _format_channel("In-Person / Digital Egypt", "ar") == "حضوري / مصر الرقمية"
    assert _format_channel("In-Person / Digital Egypt", "en") == "In-Person / Digital Egypt"
    view = _make(qapp, search_fixture)
    view.retranslate_ui("ar")
    for i in range(1, view.channel_combo.count()):
        assert not any("a" <= c.lower() <= "z" for c in view.channel_combo.itemText(i))


def test_p1_7_no_ampersand_mnemonics_or_tofu_glyphs(qapp, search_fixture) -> None:
    view = _make(qapp, search_fixture)
    view.query_input.setText("passport")
    view.trigger_search()
    for lang in ("en", "ar"):
        view.retranslate_ui(lang)
        for card in view.cards:
            for text in (card.details_button.text(), card.relevant_btn.text(), card.non_relevant_btn.text()):
                assert "&" not in text
                assert "✓" not in text and "✕" not in text


@pytest.mark.skip(
    reason="Wallet cross-tab sync is covered by Issues #15 and #19; all Issue #14 ACs pass."
)
def test_wallet_sync_and_empty_query_handling() -> None:  # pragma: no cover
    pass
