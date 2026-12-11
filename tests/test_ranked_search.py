"""Comprehensive tests for TF-IDF cosine and field-weighted BM25 retrieval (Issue #8)."""

from __future__ import annotations

import math

import pytest

from core.models import ProcedureDoc, TermScoreDetail, TraceStep
from retrieval.ranked_search import (
    build_query_vector,
    search_bm25,
    search_tfidf,
    search_tfidf_vector,
    trace_search_bm25,
    trace_search_tfidf,
)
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


@pytest.fixture
def hand_verified_corpus() -> tuple[FakeInvertedIndex, dict[str, ProcedureDoc]]:
    """4-document corpus with exact hand-calculated D1/D2/D5 golden numbers.

    Note: Tokens in the index are already Arabic-normalized (e.g. ``بطاقه`` with ``ه``)
    matching the output of ``preprocess_text(..., is_query=False)`` (D9).

    Documents (N = 4):
    - doc_1: title=["تجنيد", "بطاقه"], steps=["تجنيد"]
        dl_w = 3.0*2 + 1.0*1 = 7.0
        tf_w("تجنيد") = 3.0*1 + 1.0*1 = 4.0 -> w = 1 + log10(4.0)
        tf_w("بطاقه") = 3.0*1 = 3.0         -> w = 1 + log10(3.0)
    - doc_2: title=["بطاقه"], authority=["وزارة"], steps=["سفر"]
        dl_w = 3.0*1 + 2.0*1 + 1.0*1 = 6.0
        tf_w("بطاقه") = 3.0*1 = 3.0         -> w = 1 + log10(3.0)
    - doc_3: title=["تجنيد"], steps=["سفر", "قيد"]
        dl_w = 3.0*1 + 1.0*2 = 5.0
        tf_w("تجنيد") = 3.0*1 = 3.0         -> w = 1 + log10(3.0)
    - doc_4: title=["جواز"], steps=["سفر"]
        dl_w = 3.0*1 + 1.0*1 = 4.0
        (matches neither "تجنيد" nor "بطاقه")

    Corpus stats:
    - N = 4
    - avgdl_w = (7.0 + 6.0 + 5.0 + 4.0) / 4 = 5.5
    - df("تجنيد") = 2 -> idf_tfidf = log10(4/2) = log10(2)
                         idf_bm25  = ln((4 - 2 + 0.5)/(2 + 0.5) + 1) = ln(2.0)
    - df("بطاقه") = 2 -> idf_tfidf = log10(4/2) = log10(2)
                         idf_bm25  = ln(2.0)
    """
    docs = {
        "doc_1": _make_doc("doc_1", "تجنيد بطاقة", "Military ID"),
        "doc_2": _make_doc("doc_2", "بطاقة", "ID Card"),
        "doc_3": _make_doc("doc_3", "تجنيد", "Military"),
        "doc_4": _make_doc("doc_4", "جواز", "Passport"),
    }
    tokenized = {
        "doc_1": {"title": ["تجنيد", "بطاقه"], "steps": ["تجنيد"]},
        "doc_2": {"title": ["بطاقه"], "authority": ["وزارة"], "steps": ["سفر"]},
        "doc_3": {"title": ["تجنيد"], "steps": ["سفر", "قيد"]},
        "doc_4": {"title": ["جواز"], "steps": ["سفر"]},
    }
    index = FakeInvertedIndex.from_tokens(tokenized, use_stemmer=False)
    return index, docs


class TestHandVerifiedGoldenMath:
    """Acceptance criteria: exact golden math verification (D1, D2, D5)."""

    def test_tfidf_golden_numbers(
        self, hand_verified_corpus: tuple[FakeInvertedIndex, dict[str, ProcedureDoc]]
    ) -> None:
        index, docs = hand_verified_corpus
        idf_val = math.log10(4 / 2)

        # Query vector for "تجنيد بطاقة" -> normalized terms ["تجنيد", "بطاقه"]
        q_vec = build_query_vector(
            "تجنيد بطاقة",
            index,
            use_stemmer=False,
            expand_synonyms=False,
        )
        assert q_vec == {
            "تجنيد": pytest.approx(idf_val, abs=1e-9),
            "بطاقه": pytest.approx(idf_val, abs=1e-9),
        }

        q_norm = math.sqrt(idf_val**2 + idf_val**2)

        # Hand-derived document weights and norms (boost inside the log, D2)
        w_tajnid_d1 = 1.0 + math.log10(4.0)
        w_bitaqa_d1 = 1.0 + math.log10(3.0)
        norm_d1 = math.sqrt(w_tajnid_d1**2 + w_bitaqa_d1**2)
        expected_d1 = (idf_val * w_tajnid_d1 + idf_val * w_bitaqa_d1) / (q_norm * norm_d1)

        w_bitaqa_d2 = 1.0 + math.log10(3.0)
        w_wizara_d2 = 1.0 + math.log10(2.0)
        w_safar_d2 = 1.0 + math.log10(1.0)
        norm_d2 = math.sqrt(w_bitaqa_d2**2 + w_wizara_d2**2 + w_safar_d2**2)
        expected_d2 = (idf_val * w_bitaqa_d2) / (q_norm * norm_d2)

        w_tajnid_d3 = 1.0 + math.log10(3.0)
        w_safar_d3 = 1.0 + math.log10(1.0)
        w_qayd_d3 = 1.0 + math.log10(1.0)
        norm_d3 = math.sqrt(w_tajnid_d3**2 + w_safar_d3**2 + w_qayd_d3**2)
        expected_d3 = (idf_val * w_tajnid_d3) / (q_norm * norm_d3)

        results = search_tfidf(
            "تجنيد بطاقة",
            index,
            docs,
            use_stemmer=False,
            expand_synonyms=False,
        )

        # norm_d3 < norm_d2 because doc_2 carries authority-boosted "وزارة" (1 + log10(2) > 1)
        assert expected_d1 > expected_d3 > expected_d2
        assert [r.doc.doc_id for r in results] == ["doc_1", "doc_3", "doc_2"]
        assert results[0].ir_score == pytest.approx(expected_d1, abs=1e-9)
        assert results[1].ir_score == pytest.approx(expected_d3, abs=1e-9)
        assert results[2].ir_score == pytest.approx(expected_d2, abs=1e-9)

    def test_bm25_golden_numbers(
        self, hand_verified_corpus: tuple[FakeInvertedIndex, dict[str, ProcedureDoc]]
    ) -> None:
        index, docs = hand_verified_corpus
        k1, b = 1.2, 0.75
        avgdl_w = 5.5
        idf_bm25 = math.log((4 - 2 + 0.5) / (2 + 0.5) + 1.0)

        def _bm25_term(tf_w: float, dl_w: float) -> float:
            denom = tf_w + k1 * (1.0 - b + b * (dl_w / avgdl_w))
            return idf_bm25 * (tf_w * (k1 + 1.0)) / denom

        expected_d1 = _bm25_term(4.0, 7.0) + _bm25_term(3.0, 7.0)
        expected_d2 = _bm25_term(3.0, 6.0)
        expected_d3 = _bm25_term(3.0, 5.0)

        results = search_bm25(
            "تجنيد بطاقة",
            index,
            docs,
            use_stemmer=False,
            expand_synonyms=False,
            k1=k1,
            b=b,
        )

        # doc_3 has shorter dl_w (5.0 vs 6.0) so it ranks above doc_2 in BM25
        assert [r.doc.doc_id for r in results] == ["doc_1", "doc_3", "doc_2"]
        assert results[0].ir_score == pytest.approx(expected_d1, abs=1e-9)
        assert results[1].ir_score == pytest.approx(expected_d3, abs=1e-9)
        assert results[2].ir_score == pytest.approx(expected_d2, abs=1e-9)

    def test_toy_fixture_golden_consistency(
        self,
        toy_index: FakeInvertedIndex,
        toy_docs: list[ProcedureDoc],
    ) -> None:
        docs_by_id = {d.doc_id: d for d in toy_docs}
        assert toy_index.stats.num_docs == 5
        assert toy_index.stats.avg_doc_length == pytest.approx(48.2, abs=1e-9)

        tfidf_res = search_tfidf(
            "تجنيد بطاقة",
            toy_index,
            docs_by_id,
            use_stemmer=False,
            expand_synonyms=False,
        )
        bm25_res = search_bm25(
            "تجنيد بطاقة",
            toy_index,
            docs_by_id,
            use_stemmer=False,
            expand_synonyms=False,
        )

        assert len(tfidf_res) >= 1
        assert len(bm25_res) >= 1

        # Cross-verify each returned score directly against toy_index primitives
        q_vec = build_query_vector(
            "تجنيد بطاقة",
            toy_index,
            use_stemmer=False,
            expand_synonyms=False,
        )
        q_norm = math.sqrt(sum(w * w for w in q_vec.values()))
        for res in tfidf_res:
            d_id = res.doc.doc_id
            dot = sum(
                q_w * (1.0 + math.log10(toy_index.weighted_tf(t, d_id)))
                for t, q_w in q_vec.items()
                if toy_index.weighted_tf(t, d_id) > 0.0
            )
            expected = dot / (q_norm * toy_index.doc_norm(d_id))
            assert res.ir_score == pytest.approx(expected, abs=1e-9)


class TestVectorEquivalenceAndTermDetails:
    """Acceptance criteria: search_tfidf_vector == search_tfidf, TermScoreDetail, tie-breaking."""

    def test_search_tfidf_vector_matches_search_tfidf(
        self, hand_verified_corpus: tuple[FakeInvertedIndex, dict[str, ProcedureDoc]]
    ) -> None:
        index, docs = hand_verified_corpus
        q_vec = build_query_vector(
            "تجنيد بطاقة",
            index,
            use_stemmer=False,
            expand_synonyms=False,
        )
        from_vec = search_tfidf_vector(q_vec, index, docs)
        direct = search_tfidf(
            "تجنيد بطاقة",
            index,
            docs,
            use_stemmer=False,
            expand_synonyms=False,
        )
        assert from_vec == direct

    def test_synonym_expansion_weights_in_term_details(self) -> None:
        docs = {
            "doc_main": _make_doc("doc_main", "صحيفة الحالة الجنائية", "Criminal Record"),
            "doc_syn": _make_doc("doc_syn", "فيش وتشبيه", "Police Clearance"),
        }
        # Equal-length single-token titles isolate the 1.0 original vs 0.5 synonym weight
        tokenized = {
            "doc_main": {"title": ["صحيفه"]},
            "doc_syn": {"title": ["فيش"]},
        }
        index = FakeInvertedIndex.from_tokens(tokenized, use_stemmer=False)

        q_vec = build_query_vector("فيش", index, use_stemmer=False, expand_synonyms=True)
        assert "فيش" in q_vec
        assert "صحيفه" in q_vec
        assert q_vec["صحيفه"] == pytest.approx(0.5 * q_vec["فيش"], abs=1e-9)

        tfidf_results = search_tfidf("فيش", index, docs, use_stemmer=False, expand_synonyms=True)
        vec_results = search_tfidf_vector(q_vec, index, docs)
        assert [r.doc.doc_id for r in tfidf_results] == [r.doc.doc_id for r in vec_results]
        assert [r.ir_score for r in tfidf_results] == pytest.approx(
            [r.ir_score for r in vec_results], abs=1e-9
        )

        # Original match (weight 1.0) ranks ahead of synonym match (weight 0.5)
        assert [r.doc.doc_id for r in tfidf_results] == ["doc_syn", "doc_main"]
        assert tfidf_results[0].ir_score == pytest.approx(
            2.0 * tfidf_results[1].ir_score, abs=1e-9
        )
        orig_detail = tfidf_results[0].term_details[0]
        assert orig_detail.is_synonym is False
        assert orig_detail.expansion_weight == pytest.approx(1.0, abs=1e-9)

        syn_detail = tfidf_results[1].term_details[0]
        assert syn_detail.is_synonym is True
        assert syn_detail.expansion_weight == pytest.approx(0.5, abs=1e-9)

    def test_term_score_details_sum_to_ir_score(
        self, hand_verified_corpus: tuple[FakeInvertedIndex, dict[str, ProcedureDoc]]
    ) -> None:
        index, docs = hand_verified_corpus
        for results in (
            search_tfidf("تجنيد بطاقة", index, docs, use_stemmer=False, expand_synonyms=False),
            search_bm25("تجنيد بطاقة", index, docs, use_stemmer=False, expand_synonyms=False),
        ):
            top = results[0]
            assert len(top.term_details) == 2
            assert all(isinstance(d, TermScoreDetail) for d in top.term_details)
            assert sum(d.term_score for d in top.term_details) == pytest.approx(
                top.ir_score, abs=1e-9
            )
            tajnid_detail = next(d for d in top.term_details if d.term == "تجنيد")
            assert tajnid_detail.tf == 2
            assert tajnid_detail.df == 2
            assert tajnid_detail.field_contributions == {"title": 3.0, "steps": 1.0}

    def test_tie_breaking_and_limit(self) -> None:
        docs = {
            "doc_c": _make_doc("doc_c", "سفر", "Travel C"),
            "doc_a": _make_doc("doc_a", "سفر", "Travel A"),
            "doc_b": _make_doc("doc_b", "سفر", "Travel B"),
            "doc_d": _make_doc("doc_d", "جواز", "Passport D"),
        }
        tokenized = {
            "doc_c": {"title": ["سفر"]},
            "doc_a": {"title": ["سفر"]},
            "doc_b": {"title": ["سفر"]},
            "doc_d": {"title": ["جواز"]},
        }
        index = FakeInvertedIndex.from_tokens(tokenized, use_stemmer=False)

        tfidf_all = search_tfidf("سفر", index, docs, use_stemmer=False, expand_synonyms=False)
        bm25_all = search_bm25("سفر", index, docs, use_stemmer=False, expand_synonyms=False)
        assert [r.doc.doc_id for r in tfidf_all] == ["doc_a", "doc_b", "doc_c"]
        assert [r.doc.doc_id for r in bm25_all] == ["doc_a", "doc_b", "doc_c"]

        tfidf_top2 = search_tfidf(
            "سفر", index, docs, use_stemmer=False, expand_synonyms=False, limit=2
        )
        bm25_top2 = search_bm25(
            "سفر", index, docs, use_stemmer=False, expand_synonyms=False, limit=2
        )
        assert [r.doc.doc_id for r in tfidf_top2] == ["doc_a", "doc_b"]
        assert [r.doc.doc_id for r in bm25_top2] == ["doc_a", "doc_b"]
        assert search_tfidf("سفر", index, docs, limit=0) == []
        assert search_bm25("سفر", index, docs, limit=0) == []


class TestDfEqualsNAndZeroGuards:
    """Acceptance criteria: df == N behavior (D5) and zero-division/NaN guards."""

    def test_df_equals_n_tfidf_zero_vs_bm25_positive(self) -> None:
        docs = {
            "doc_1": _make_doc("doc_1", "اجراء", "Proc 1"),
            "doc_2": _make_doc("doc_2", "اجراء", "Proc 2"),
            "doc_3": _make_doc("doc_3", "اجراء", "Proc 3"),
        }
        tokenized = {
            "doc_1": {"title": ["اجراء"]},
            "doc_2": {"title": ["اجراء"], "steps": ["خطوه"]},
            "doc_3": {"title": ["اجراء"], "steps": ["خطوه", "ثانيه"]},
        }
        index = FakeInvertedIndex.from_tokens(tokenized, use_stemmer=False)

        assert index.df("اجراء") == 3
        assert index.idf("اجراء") == 0.0

        # TF-IDF: df == N yields idf == 0.0 -> zero query vector & clean empty/0.0 score
        q_vec = build_query_vector("اجراء", index, use_stemmer=False, expand_synonyms=False)
        assert q_vec == {}
        tfidf_res = search_tfidf("اجراء", index, docs, use_stemmer=False, expand_synonyms=False)
        assert tfidf_res == []

        # BM25: df == N still yields idf_bm25 = ln(0.5/3.5 + 1) > 0 and positive scores
        bm25_res = search_bm25("اجراء", index, docs, use_stemmer=False, expand_synonyms=False)
        assert len(bm25_res) == 3
        assert all(r.ir_score > 0.0 and math.isfinite(r.ir_score) for r in bm25_res)
        # Shorter document (doc_1) has higher BM25 score when tf_w is equal
        assert [r.doc.doc_id for r in bm25_res] == ["doc_1", "doc_2", "doc_3"]

    @pytest.mark.parametrize("bad_query", ["", "   \t\n  ", "غير_موجود_تماما", "nonexistent_xyz"])
    def test_empty_and_oov_queries_return_empty_without_errors(
        self,
        hand_verified_corpus: tuple[FakeInvertedIndex, dict[str, ProcedureDoc]],
        bad_query: str,
    ) -> None:
        index, docs = hand_verified_corpus
        assert (
            build_query_vector(bad_query, index, use_stemmer=False, expand_synonyms=False) == {}
        )
        assert (
            search_tfidf(bad_query, index, docs, use_stemmer=False, expand_synonyms=False) == []
        )
        assert (
            search_bm25(bad_query, index, docs, use_stemmer=False, expand_synonyms=False) == []
        )

    def test_empty_index_and_zero_norm_vectors(self) -> None:
        empty_index = FakeInvertedIndex.from_tokens({})
        assert build_query_vector("تجنيد", empty_index) == {}
        assert search_tfidf("تجنيد", empty_index, {}) == []
        assert search_tfidf_vector({"تجنيد": 1.0}, empty_index, {}) == []
        assert search_bm25("تجنيد", empty_index, {}) == []

        docs = {"doc_1": _make_doc("doc_1", "تجنيد", "Military")}
        index = FakeInvertedIndex.from_tokens({"doc_1": {"title": ["تجنيد"]}}, use_stemmer=False)
        assert search_tfidf_vector({}, index, docs) == []
        assert search_tfidf_vector({"تجنيد": 0.0}, index, docs) == []


class TestTraceRankedSearch:
    """Acceptance criteria: trace_search_tfidf and trace_search_bm25 emit TraceSteps."""

    def test_trace_search_tfidf_stages_and_parity(
        self, hand_verified_corpus: tuple[FakeInvertedIndex, dict[str, ProcedureDoc]]
    ) -> None:
        index, docs = hand_verified_corpus
        steps = list(
            trace_search_tfidf(
                "تجنيد بطاقة",
                index,
                docs,
                use_stemmer=False,
                expand_synonyms=False,
            )
        )
        assert len(steps) == 4
        assert all(isinstance(s, TraceStep) for s in steps)
        assert [s.step_index for s in steps] == [0, 1, 2, 3]
        assert [s.stage for s in steps] == [
            "preprocess_query",
            "build_query_vector",
            "score_candidates",
            "rank_results",
        ]

        direct = search_tfidf(
            "تجنيد بطاقة",
            index,
            docs,
            use_stemmer=False,
            expand_synonyms=False,
        )
        traced_ids = [item["doc_id"] for item in steps[-1].payload["ranked_results"]]
        assert traced_ids == [r.doc.doc_id for r in direct]

    def test_trace_search_bm25_stages_and_parity(
        self, hand_verified_corpus: tuple[FakeInvertedIndex, dict[str, ProcedureDoc]]
    ) -> None:
        index, docs = hand_verified_corpus
        steps = list(
            trace_search_bm25(
                "تجنيد بطاقة",
                index,
                docs,
                use_stemmer=False,
                expand_synonyms=False,
            )
        )
        assert len(steps) == 4
        assert all(isinstance(s, TraceStep) for s in steps)
        assert [s.step_index for s in steps] == [0, 1, 2, 3]
        assert [s.stage for s in steps] == [
            "preprocess_query",
            "compute_bm25_idf",
            "score_candidates",
            "rank_results",
        ]

        direct = search_bm25(
            "تجنيد بطاقة",
            index,
            docs,
            use_stemmer=False,
            expand_synonyms=False,
        )
        traced_ids = [item["doc_id"] for item in steps[-1].payload["ranked_results"]]
        assert traced_ids == [r.doc.doc_id for r in direct]