"""Comprehensive tests for Shunting-Yard Boolean retrieval (Issue #7)."""

from __future__ import annotations

import pytest

from core.models import ProcedureDoc, TraceStep
from core.preprocessing import preprocess_text
from retrieval.boolean_search import boolean_search, trace_boolean_search
from tests.fakes import FakeInvertedIndex


def _make_doc(doc_id: str, title_ar: str, title_en: str) -> ProcedureDoc:
    return ProcedureDoc(
        doc_id=doc_id,
        title_ar=title_ar,
        title_en=title_en,
        authority="وزارة الداخلية",
        channel="In-Person",
        processing_days=3,
        fee_egp=100.0,
        required_doc_ids=[],
        steps=["خطوة 1"],
        fees_and_time="100 جنيه",
        legal_basis="قانون",
        source_url="https://digital.gov.eg/",
        last_verified="2026-10-01",
    )


def _query_tokens(text: str) -> list[str]:
    """Produce the exact normalized/Franco tokens used by Boolean query terms."""
    return [
        tok
        for tok, _weight in preprocess_text(
            text,
            use_stemmer=False,
            expand_synonyms=False,
            is_query=True,
        )
    ]


@pytest.fixture
def boolean_corpus() -> tuple[FakeInvertedIndex, dict[str, ProcedureDoc]]:
    """Deterministic bilingual index covering Arabic, English, Franco, and attached tokens."""
    docs = {
        "proc_a": _make_doc("proc_a", "تأجيل التجنيد للطلاب", "Military Postponement"),
        "proc_b": _make_doc("proc_b", "تصريح سفر للخارج", "Travel Permit"),
        "proc_c": _make_doc("proc_c", "استخراج جواز سفر", "Passport Issuance"),
        "proc_d": _make_doc("proc_d", "تجديد جواز وتصريح", "Renewal Permit"),
        "proc_e": _make_doc("proc_e", "فيش وتشبيه جنائي", "Criminal Record"),
    }
    tokenized = {
        "proc_a": {
            "title": ["تجنيد", "طلاب"] + _query_tokens("military postponement"),
        },
        "proc_b": {
            "title": ["سفر", "خارج"] + _query_tokens("travel permit"),
        },
        "proc_c": {
            "title": ["جواز", "سفر"] + _query_tokens("passport issuance"),
        },
        "proc_d": {
            "title": ["وجواز", "تجديد"] + _query_tokens("renewal"),
        },
        "proc_e": {
            "title": ["فيش", "تشبيه"] + _query_tokens("fish w tashbeeh criminal record"),
        },
    }
    index = FakeInvertedIndex.from_tokens(tokenized, use_stemmer=False)
    return index, docs


class TestBooleanPrecedenceAndOperators:
    """Acceptance criteria: NOT > AND > OR, Arabic/English operators, D6 & D11."""

    def test_arabic_compound_precedence(
        self, boolean_corpus: tuple[FakeInvertedIndex, dict[str, ProcedureDoc]]
    ) -> None:
        index, docs = boolean_corpus
        # (تجنيد أو سفر) -> {proc_a, proc_b, proc_c}
        # ليس جواز -> U - {proc_c} = {proc_a, proc_b, proc_d, proc_e}
        # Intersection -> {proc_a, proc_b}
        results = boolean_search(
            "(تجنيد أو سفر) و ليس جواز",
            index,
            docs,
            use_stemmer=False,
        )
        assert [r.doc.doc_id for r in results] == ["proc_a", "proc_b"]
        assert all(r.ir_score == 1.0 for r in results)

    def test_english_compound_precedence(
        self, boolean_corpus: tuple[FakeInvertedIndex, dict[str, ProcedureDoc]]
    ) -> None:
        index, docs = boolean_corpus
        # Without parentheses: military OR travel AND NOT passport
        # Precedence NOT > AND > OR -> military OR (travel AND (NOT passport))
        # travel={proc_b}, NOT passport={proc_a, proc_b, proc_d, proc_e} -> {proc_b}
        # military={proc_a} OR {proc_b} -> {proc_a, proc_b}
        results = boolean_search(
            "military OR travel AND NOT passport",
            index,
            docs,
            use_stemmer=False,
        )
        assert [r.doc.doc_id for r in results] == ["proc_a", "proc_b"]
        assert all(r.ir_score == 1.0 for r in results)

    def test_case_insensitive_english_operators(
        self, boolean_corpus: tuple[FakeInvertedIndex, dict[str, ProcedureDoc]]
    ) -> None:
        index, docs = boolean_corpus
        results = boolean_search(
            "(military or travel) and not passport",
            index,
            docs,
            use_stemmer=False,
        )
        assert [r.doc.doc_id for r in results] == ["proc_a", "proc_b"]

    def test_unhamzated_arabic_or_operator(
        self, boolean_corpus: tuple[FakeInvertedIndex, dict[str, ProcedureDoc]]
    ) -> None:
        index, docs = boolean_corpus
        results = boolean_search("تجنيد او سفر", index, docs, use_stemmer=False)
        assert [r.doc.doc_id for r in results] == ["proc_a", "proc_b", "proc_c"]

    def test_attached_prefix_not_split_as_operator_d6(
        self, boolean_corpus: tuple[FakeInvertedIndex, dict[str, ProcedureDoc]]
    ) -> None:
        index, docs = boolean_corpus
        # "وجواز" must stay a single term matching only proc_d, NOT "و جواز"
        results = boolean_search("وجواز", index, docs, use_stemmer=False)
        assert [r.doc.doc_id for r in results] == ["proc_d"]

    def test_adjacent_terms_implicit_and_d6(
        self, boolean_corpus: tuple[FakeInvertedIndex, dict[str, ProcedureDoc]]
    ) -> None:
        index, docs = boolean_corpus
        # "جواز سفر" -> implicit AND -> only proc_c has both
        results = boolean_search("جواز سفر", index, docs, use_stemmer=False)
        assert [r.doc.doc_id for r in results] == ["proc_c"]
        assert results[0].matched_terms == ["جواز", "سفر"]

    def test_latin_w_not_treated_as_operator_d6(
        self, boolean_corpus: tuple[FakeInvertedIndex, dict[str, ProcedureDoc]]
    ) -> None:
        index, docs = boolean_corpus
        # "w" is treated as a TERM (not an operator), surrounded by implicit ANDs
        results = boolean_search("fish w tashbeeh", index, docs, use_stemmer=False)
        assert [r.doc.doc_id for r in results] == ["proc_e"]

        # Verify trace classifies "w" as TERM rather than AND/OR
        steps = list(
            trace_boolean_search("fish w tashbeeh", index, docs, use_stemmer=False)
        )
        explicit_tokens = steps[0].payload["explicit_tokens"]
        w_tokens = [t for t in explicit_tokens if t["raw"] == "w"]
        assert w_tokens == [{"kind": "TERM", "raw": "w", "implicit": False}]

        # Trailing "w" is a valid term (unlike trailing "و" which raises ValueError)
        trailing_w = boolean_search("fish w", index, docs, use_stemmer=False)
        assert [r.doc.doc_id for r in trailing_w] == ["proc_e"]

    def test_franco_boolean_query_with_operators(
        self, boolean_corpus: tuple[FakeInvertedIndex, dict[str, ProcedureDoc]]
    ) -> None:
        index, docs = boolean_corpus
        # "tagneed" -> "تجنيد" (proc_a)
        results = boolean_search("tagneed AND NOT passport", index, docs, use_stemmer=False)
        assert [r.doc.doc_id for r in results] == ["proc_a"]

    def test_standalone_not_returns_all_non_matching_docs(
        self, boolean_corpus: tuple[FakeInvertedIndex, dict[str, ProcedureDoc]]
    ) -> None:
        index, docs = boolean_corpus
        results = boolean_search("NOT passport", index, docs, use_stemmer=False)
        assert [r.doc.doc_id for r in results] == ["proc_a", "proc_b", "proc_d", "proc_e"]
        assert all(r.ir_score == 1.0 for r in results)

    def test_arabic_standalone_not(
        self, boolean_corpus: tuple[FakeInvertedIndex, dict[str, ProcedureDoc]]
    ) -> None:
        index, docs = boolean_corpus
        results = boolean_search("ليس سفر", index, docs, use_stemmer=False)
        assert [r.doc.doc_id for r in results] == ["proc_a", "proc_d", "proc_e"]

    def test_a_and_not_b_and_implicit_not(
        self, boolean_corpus: tuple[FakeInvertedIndex, dict[str, ProcedureDoc]]
    ) -> None:
        index, docs = boolean_corpus
        r1 = boolean_search("سفر AND NOT جواز", index, docs, use_stemmer=False)
        r2 = boolean_search("سفر ليس جواز", index, docs, use_stemmer=False)
        assert [r.doc.doc_id for r in r1] == ["proc_b"]
        assert [r.doc.doc_id for r in r2] == ["proc_b"]

    def test_results_sorted_by_ascending_doc_id_d11(
        self, boolean_corpus: tuple[FakeInvertedIndex, dict[str, ProcedureDoc]]
    ) -> None:
        index, docs = boolean_corpus
        results = boolean_search("NOT nonexistent_term", index, docs, use_stemmer=False)
        doc_ids = [r.doc.doc_id for r in results]
        assert doc_ids == sorted(docs.keys())
        assert all(r.ir_score == 1.0 for r in results)

    def test_toy_fixture_integration(
        self,
        toy_index: FakeInvertedIndex,
        toy_docs: list[ProcedureDoc],
    ) -> None:
        docs_by_id = {d.doc_id: d for d in toy_docs}
        results = boolean_search("تجنيد", toy_index, docs_by_id, use_stemmer=False)
        assert len(results) >= 1
        assert [r.doc.doc_id for r in results] == sorted(r.doc.doc_id for r in results)
        assert all(r.ir_score == 1.0 for r in results)


class TestBooleanValidationErrors:
    """Acceptance criteria: descriptive ValueError on invalid queries."""

    @pytest.mark.parametrize(
        "bad_query",
        [
            "",
            "   \t\n  ",
            "()",
            "(تجنيد AND سفر",
            "تجنيد AND سفر)",
            "((تجنيد OR سفر)",
            "تجنيد AND",
            "تجنيد OR",
            "تجنيد و",
            "تجنيد أو",
            "تجنيد NOT",
            "NOT",
            "ليس",
            "AND تجنيد",
            "OR تجنيد",
            "و تجنيد",
            "أو تجنيد",
            "تجنيد AND OR سفر",
            "تجنيد OR AND سفر",
            "NOT AND تجنيد",
            "(AND تجنيد)",
            "(تجنيد OR)",
        ],
    )
    def test_malformed_queries_raise_value_error(
        self,
        boolean_corpus: tuple[FakeInvertedIndex, dict[str, ProcedureDoc]],
        bad_query: str,
    ) -> None:
        index, docs = boolean_corpus
        with pytest.raises(ValueError):
            boolean_search(bad_query, index, docs, use_stemmer=False)

    def test_empty_index_returns_empty_list(self) -> None:
        empty_index = FakeInvertedIndex.from_tokens({})
        assert boolean_search("تجنيد", empty_index, {}, use_stemmer=False) == []
        assert boolean_search("NOT تجنيد", empty_index, {}, use_stemmer=False) == []


class TestTraceBooleanSearch:
    """Acceptance criteria: trace_boolean_search yields sequential TraceSteps."""

    def test_trace_steps_cover_tokens_postfix_and_set_ops(
        self, boolean_corpus: tuple[FakeInvertedIndex, dict[str, ProcedureDoc]]
    ) -> None:
        index, docs = boolean_corpus
        steps = list(
            trace_boolean_search(
                "(تجنيد أو سفر) و ليس جواز",
                index,
                docs,
                use_stemmer=False,
            )
        )

        assert len(steps) >= 7
        assert all(isinstance(s, TraceStep) for s in steps)
        assert [s.step_index for s in steps] == list(range(len(steps)))

        stages = [s.stage for s in steps]
        assert stages[0] == "tokenize"
        assert stages[1] == "shunting_yard"
        assert "postings_lookup" in stages
        assert "set_or" in stages
        assert "set_not" in stages
        assert "set_and" in stages
        assert stages[-1] == "rank_results"

        # Final trace payload matches boolean_search output
        direct = boolean_search(
            "(تجنيد أو سفر) و ليس جواز",
            index,
            docs,
            use_stemmer=False,
        )
        assert steps[-1].payload["matched_doc_ids"] == [r.doc.doc_id for r in direct]