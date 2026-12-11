"""Tests for retrieval/engine.py — Search Engine Facade (Issue #23)."""

from __future__ import annotations

import inspect
import json
import unicodedata
from pathlib import Path

import pytest

from core.models import ProcedureDoc, SearchResult, TraceStep
from retrieval import engine as engine_module
from retrieval.engine import (
    SearchFilters,
    build_snippet,
    filter_results,
    highlight_spans,
    refine_with_feedback,
    run_query,
    trace_refine_with_feedback,
    trace_run_query,
)
from retrieval.ranked_search import search_bm25, search_tfidf


def _docs_map(toy_docs: list[ProcedureDoc]) -> dict[str, ProcedureDoc]:
    return {d.doc_id: d for d in toy_docs}


# --------------------------------------------------------------------------- #
# run_query orchestration & model dispatch
# --------------------------------------------------------------------------- #
class TestRunQuery:
    def test_empty_or_whitespace_query_returns_empty_list(self, toy_index, toy_docs) -> None:
        docs = _docs_map(toy_docs)
        for model in ("bm25", "tfidf", "boolean"):
            assert run_query("", toy_index, docs, model=model) == []  # type: ignore[arg-type]
            assert run_query("   \t\n ", toy_index, docs, model=model) == []  # type: ignore[arg-type]

    def test_unsupported_model_raises_value_error(self, toy_index, toy_docs) -> None:
        with pytest.raises(ValueError, match="Unsupported retrieval model"):
            run_query("تجنيد", toy_index, _docs_map(toy_docs), model="hybrid_rrf")  # type: ignore[arg-type]

    def test_pure_ir_beta_zero_matches_direct_bm25_and_tfidf_order(self, toy_index, toy_docs) -> None:
        docs = _docs_map(toy_docs)
        direct_bm25 = search_bm25("تجنيد", toy_index, docs, use_stemmer=False)
        facade_bm25 = run_query("تجنيد", toy_index, docs, model="bm25", beta=0.0, use_stemmer=False)
        assert [r.doc.doc_id for r in facade_bm25] == [r.doc.doc_id for r in direct_bm25]
        assert facade_bm25[0].doc.doc_id == "proc_military_postpone"
        assert facade_bm25[0].final_score == pytest.approx(facade_bm25[0].ir_score)
        assert facade_bm25[0].snippet  # snippet populated by facade

        direct_tfidf = search_tfidf("تجنيد", toy_index, docs, use_stemmer=False)
        facade_tfidf = run_query("تجنيد", toy_index, docs, model="tfidf", beta=0.0, use_stemmer=False)
        assert [r.doc.doc_id for r in facade_tfidf] == [r.doc.doc_id for r in direct_tfidf]

    def test_boolean_model_returns_ascending_doc_ids_with_score_one(self, toy_index, toy_docs) -> None:
        docs = _docs_map(toy_docs)
        results = run_query(
            "تجنيد OR جنائية",
            toy_index,
            docs,
            model="boolean",
            use_stemmer=False,
        )
        assert results
        assert [r.doc.doc_id for r in results] == sorted(r.doc.doc_id for r in results)
        assert all(r.ir_score == pytest.approx(1.0) for r in results)

    def test_wallet_blend_promotes_owned_procedure_when_beta_positive(self, toy_index, toy_docs) -> None:
        docs = _docs_map(toy_docs)
        # Query hits multiple procedures; own all required docs of proc_birth_cert
        birth_reqs = set(docs["proc_birth_cert"].required_doc_ids)
        # Use a query matching multiple docs (e.g. "استخراج" appears in 4 toy docs)
        pure = run_query("استخراج", toy_index, docs, model="bm25", beta=0.0, use_stemmer=False)
        assert len(pure) >= 2

        blended = run_query(
            "استخراج",
            toy_index,
            docs,
            model="bm25",
            owned_doc_ids=birth_reqs,
            beta=0.8,
            use_stemmer=False,
        )
        assert blended[0].doc.doc_id == "proc_birth_cert"
        assert blended[0].readiness_score == pytest.approx(1.0)
        assert blended[0].missing_doc_ids == []

    def test_franco_query_tagneed_returns_military_postpone(self, toy_index, toy_docs) -> None:
        docs = _docs_map(toy_docs)
        results = run_query("tagneed", toy_index, docs, model="bm25", use_stemmer=False)
        assert results
        assert results[0].doc.doc_id == "proc_military_postpone"

    def test_typo_query_recovers_sensible_results(self, toy_index, toy_docs) -> None:
        docs = _docs_map(toy_docs)
        # "تجنييد" is edit distance 1 from "تجنيد" in toy_index
        results = run_query("تجنييد", toy_index, docs, model="bm25", use_stemmer=False)
        assert results
        assert results[0].doc.doc_id == "proc_military_postpone"

        # Truly unrelated gibberish still returns []
        assert run_query("zzzz_nonexistent_qwerty", toy_index, docs, model="bm25") == []

    def test_limit_and_filters_chain_deterministically(self, toy_index, toy_docs) -> None:
        docs = _docs_map(toy_docs)
        limited = run_query("استخراج", toy_index, docs, model="bm25", limit=2, use_stemmer=False)
        assert len(limited) == 2

        flt = SearchFilters(max_days=2)
        filtered = run_query("استخراج", toy_index, docs, model="bm25", filters=flt, use_stemmer=False)
        assert filtered
        assert all(r.doc.processing_days <= 2 for r in filtered)


# --------------------------------------------------------------------------- #
# filter_results
# --------------------------------------------------------------------------- #
class TestFilterResults:
    def test_empty_filters_return_input_unchanged(self, toy_docs) -> None:
        sample = [SearchResult(doc=d, ir_score=1.0) for d in toy_docs]
        out = filter_results(sample, SearchFilters())
        assert [r.doc.doc_id for r in out] == [r.doc.doc_id for r in sample]
        assert out is not sample  # returns fresh list copy

    def test_filter_by_authority_channel_and_max_days(self, toy_docs) -> None:
        sample = [SearchResult(doc=d, ir_score=1.0) for d in toy_docs]

        # Authority filter
        target_auth = toy_docs[0].authority
        by_auth = filter_results(sample, SearchFilters(authorities=frozenset({target_auth})))
        assert by_auth
        assert all(r.doc.authority == target_auth for r in by_auth)

        # Channel filter (supports both full string and split component like "Digital Egypt")
        target_channel = toy_docs[0].channel
        by_chan = filter_results(sample, SearchFilters(channels=frozenset({target_channel})))
        assert by_chan
        assert any(r.doc.doc_id == toy_docs[0].doc_id for r in by_chan)

        # max_days filter
        by_days = filter_results(sample, SearchFilters(max_days=3))
        assert by_days
        assert all(r.doc.processing_days <= 3 for r in by_days)
        assert filter_results(sample, SearchFilters(max_days=-1)) == []


# --------------------------------------------------------------------------- #
# refine_with_feedback (Rocchio orchestration)
# --------------------------------------------------------------------------- #
class TestRefineWithFeedback:
    def test_empty_feedback_returns_original_tfidf_ranking(self, toy_index, toy_docs) -> None:
        docs = _docs_map(toy_docs)
        baseline = search_tfidf("تجنيد", toy_index, docs, use_stemmer=False)
        refined, delta = refine_with_feedback(
            "تجنيد",
            toy_index,
            docs,
            relevant_doc_ids=[],
            non_relevant_doc_ids=[],
            use_stemmer=False,
        )
        assert [r.doc.doc_id for r in refined] == [r.doc.doc_id for r in baseline]
        assert all(old == pytest.approx(new) for old, new in delta.values())

    def test_liked_procedure_ranks_higher_on_toy_fixture(self, toy_index, toy_docs) -> None:
        docs = _docs_map(toy_docs)
        # Query "استخراج" matches 4 procedures; mark proc_enrollment as relevant
        refined, delta = refine_with_feedback(
            "استخراج",
            toy_index,
            docs,
            relevant_doc_ids=["proc_enrollment"],
            non_relevant_doc_ids=["proc_birth_cert"],
            use_stemmer=False,
        )
        assert refined
        assert refined[0].doc.doc_id == "proc_enrollment"
        assert refined[0].snippet
        # Delta map contains newly expanded terms with old=0.0, new>0.0
        assert any(old == 0.0 and new > 0.0 for old, new in delta.values())


# --------------------------------------------------------------------------- #
# highlight_spans & build_snippet (Unicode & Arabic normalization safety)
# --------------------------------------------------------------------------- #
class TestHighlightAndSnippets:
    def test_arabic_normalization_aware_spans_preserve_combining_marks(self) -> None:
        text = "استخراج بِطَـاقَةٌ الرّقْم القَوْمِيّ فوراً"
        spans = highlight_spans(text, ["بطاقة", "القومي"])
        assert len(spans) == 2
        s1, e1 = spans[0]
        s2, e2 = spans[1]
        assert text[s1:e1] == "بِطَـاقَةٌ"
        assert text[s2:e2] == "القَوْمِيّ"
        # End indices must never leave a dangling combining mark after the span
        for _s, e in spans:
            if e < len(text):
                assert not unicodedata.category(text[e]).startswith("M")

    def test_english_case_insensitive_and_plural_highlighting(self) -> None:
        text = "Apply for National ID Cards and Passport renewal online."
        spans = highlight_spans(text, ["national", "card", "passport"])
        matched_texts = [text[s:e] for s, e in spans]
        assert matched_texts == ["National", "Cards", "Passport"]

    def test_overlapping_terms_are_merged_and_sorted(self) -> None:
        text = "تجديد جواز السفر المصري"
        spans = highlight_spans(text, ["جواز", "جواز السفر"])
        assert len(spans) == 1
        assert text[spans[0][0] : spans[0][1]] == "جواز السفر"

    def test_build_snippet_centers_on_match_and_never_splits_combining_marks(self) -> None:
        doc = ProcedureDoc(
            doc_id="p_test",
            title_ar="إِجْرَاءٌ طَوِيلٌ جِدّاً " * 6,
            title_en="Very Long Procedure",
            authority="وِزَارَةُ الدَّاخِلِيَّةِ",
            steps=["الخطوة الأولى تحضير الأوراق المطلوبة", "تَقْدِيمُ طَلَبِ التَّجْنِيدِ بِالقِسْمِ"],
        )
        snippet = build_snippet(doc, ["تجنيد"], width=80)
        assert snippet
        assert "التَّجْنِيدِ" in snippet
        # Ensure first non-ellipsis char is not a stray combining mark
        core_text = snippet.strip("…")
        assert core_text
        assert not unicodedata.category(core_text[0]).startswith("M")
        assert build_snippet(doc, ["تجنيد"], width=0) == ""


# --------------------------------------------------------------------------- #
# Two-Function trace_* compliance & layer purity (D3, CI parity)
# --------------------------------------------------------------------------- #
class TestEngineTracesAndPurity:
    def test_trace_signatures_match_pure_functions_exactly(self) -> None:
        for pure_fn, trace_fn in (
            (run_query, trace_run_query),
            (refine_with_feedback, trace_refine_with_feedback),
        ):
            p_params = inspect.signature(pure_fn).parameters
            t_params = inspect.signature(trace_fn).parameters
            assert list(p_params) == list(t_params)
            assert {k: v.default for k, v in p_params.items()} == {
                k: v.default for k, v in t_params.items()
            }

    def test_trace_run_query_emits_sequential_json_serializable_steps(self, toy_index, toy_docs) -> None:
        docs = _docs_map(toy_docs)
        steps = list(trace_run_query("tagneed", toy_index, docs, model="bm25", use_stemmer=False))
        assert steps
        assert all(isinstance(s, TraceStep) for s in steps)
        assert [s.step_index for s in steps] == list(range(len(steps)))
        assert steps[-1].stage == "done"
        assert "proc_military_postpone" in steps[-1].payload["doc_ids"]
        for s in steps:
            assert s.description
            json.dumps(s.payload, ensure_ascii=False)

    def test_trace_refine_with_feedback_emits_sequential_steps(self, toy_index, toy_docs) -> None:
        docs = _docs_map(toy_docs)
        steps = list(
            trace_refine_with_feedback(
                "استخراج",
                toy_index,
                docs,
                ["proc_enrollment"],
                [],
                use_stemmer=False,
            )
        )
        assert [s.step_index for s in steps] == list(range(len(steps)))
        assert [s.stage for s in steps] == [
            "build_query_vector",
            "rocchio_refine",
            "search_tfidf_vector",
        ]
        for s in steps:
            json.dumps(s.payload, ensure_ascii=False)

    def test_engine_module_layer_purity(self) -> None:
        source = Path(engine_module.__file__).read_text(encoding="utf-8")
        imports = [
            line.strip()
            for line in source.splitlines()
            if line.lstrip().startswith(("import ", "from "))
        ]
        forbidden = ("PySide6", "pyqtgraph", "ui.", "tests", "core.indexer", "core.ingestion")
        assert not [line for line in imports if any(f in line for f in forbidden)]
        assert "open(" not in source