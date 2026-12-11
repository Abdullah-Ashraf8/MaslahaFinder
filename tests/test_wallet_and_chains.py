"""Tests for My Documents Wallet persistence and readiness re-ranking (Issue #9)."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest

from core.models import ProcedureDoc, SearchResult
from core.paths import user_data_path
from core.preprocessing import preprocess_text
from retrieval.ranked_search import search_bm25
from retrieval.wallet_ranker import apply_wallet_ranking, load_wallet, save_wallet
from tests.fakes import FakeInvertedIndex


def _make_doc(
    doc_id: str,
    title_ar: str,
    title_en: str,
    required_doc_ids: list[str],
) -> ProcedureDoc:
    return ProcedureDoc(
        doc_id=doc_id,
        title_ar=title_ar,
        title_en=title_en,
        authority="وزارة الداخلية",
        channel="In-Person",
        processing_days=3,
        fee_egp=100.0,
        required_doc_ids=required_doc_ids,
        steps=["خطوة 1"],
        fees_and_time="100 جنيه",
        legal_basis="قانون",
        source_url="https://digital.gov.eg/",
        last_verified="2026-10-01",
    )


def _make_result(doc: ProcedureDoc, ir_score: float) -> SearchResult:
    return SearchResult(
        doc=doc,
        ir_score=ir_score,
        readiness_score=0.0,
        final_score=ir_score,
        matched_terms=["تجنيد"],
        owned_doc_ids=[],
        missing_doc_ids=[],
        term_details=[],
        snippet="",
    )


def _index_tokens(text: str) -> list[str]:
    """Normalize index tokens with preprocess_text(..., is_query=False) (D9)."""
    return [
        tok
        for tok, _weight in preprocess_text(
            text,
            use_stemmer=False,
            expand_synonyms=False,
            is_query=False,
        )
    ]


class TestWalletPersistence:
    """Acceptance criteria: UTF-8 persistence, updated_at, missing/corrupted handling."""

    def test_save_and_load_round_trip_with_updated_at(self, tmp_user_dir: Path) -> None:
        wallet_file = user_data_path("wallet_state.json")
        owned = {"doc_national_id", "doc_birth_cert", "doc_بطاقة_شخصية"}

        save_wallet(wallet_file, owned)
        assert wallet_file.exists()

        raw_text = wallet_file.read_text(encoding="utf-8")
        # ensure_ascii=False keeps Arabic characters unescaped in JSON
        assert "doc_بطاقة_شخصية" in raw_text

        parsed = json.loads(raw_text)
        assert parsed["owned_doc_ids"] == sorted(owned)
        assert "updated_at" in parsed
        # Valid ISO-8601 timestamp
        parsed_dt = datetime.fromisoformat(parsed["updated_at"])
        assert parsed_dt.tzinfo is not None

        reloaded = load_wallet(wallet_file)
        assert reloaded == owned

    def test_missing_wallet_returns_empty_set(self, tmp_path: Path) -> None:
        missing_path = tmp_path / "does_not_exist" / "wallet_state.json"
        assert load_wallet(missing_path) == set()

    @pytest.mark.parametrize(
        "corrupted_content",
        [
            "",
            "{not valid json",
            "[]",
            '"just a string"',
            "12345",
            '{"wrong_key": ["doc_1"]}',
            '{"owned_doc_ids": "not_a_list"}',
            '{"owned_doc_ids": {"a": 1}}',
            '{"owned_doc_ids": [123, null]}',
        ],
    )
    def test_corrupted_wallet_returns_empty_set(
        self,
        tmp_path: Path,
        corrupted_content: str,
    ) -> None:
        wallet_file = tmp_path / "wallet_state.json"
        wallet_file.write_text(corrupted_content, encoding="utf-8")
        assert load_wallet(wallet_file) == set()

    def test_save_wallet_strips_blank_entries_and_overwrites_cleanly(
        self, tmp_path: Path
    ) -> None:
        wallet_file = tmp_path / "nested" / "wallet_state.json"
        save_wallet(wallet_file, {"doc_a", "  ", ""})
        assert load_wallet(wallet_file) == {"doc_a"}

        save_wallet(wallet_file, set())
        assert load_wallet(wallet_file) == set()


class TestWalletReadinessRanking:
    """Acceptance criteria: R(d), alpha/beta blending, D13 min-max guard, tie-breaking."""

    def test_readiness_ratio_and_owned_missing_lists(self) -> None:
        doc_partial = _make_doc(
            "proc_partial",
            "إجراء جزئي",
            "Partial Proc",
            ["doc_id", "doc_birth", "doc_photo", "doc_form"],
        )
        doc_empty_req = _make_doc(
            "proc_empty_req",
            "إجراء بدون مستندات",
            "No Docs Proc",
            [],
        )
        doc_full = _make_doc(
            "proc_full",
            "إجراء مكتمل",
            "Full Proc",
            ["doc_id", "doc_birth"],
        )

        wallet = {"doc_id", "doc_birth", "doc_unrelated"}
        results = [
            _make_result(doc_partial, 0.9),
            _make_result(doc_empty_req, 0.5),
            _make_result(doc_full, 0.7),
        ]

        reranked = apply_wallet_ranking(results, wallet, alpha=0.7, beta=0.3)
        by_id = {r.doc.doc_id: r for r in reranked}

        # proc_partial: 2 of 4 owned -> R(d) = 0.5
        assert by_id["proc_partial"].readiness_score == pytest.approx(0.5, abs=1e-9)
        assert by_id["proc_partial"].owned_doc_ids == ["doc_id", "doc_birth"]
        assert by_id["proc_partial"].missing_doc_ids == ["doc_photo", "doc_form"]

        # proc_empty_req: empty D_req -> R(d) = 1.0
        assert by_id["proc_empty_req"].readiness_score == pytest.approx(1.0, abs=1e-9)
        assert by_id["proc_empty_req"].owned_doc_ids == []
        assert by_id["proc_empty_req"].missing_doc_ids == []

        # proc_full: 2 of 2 owned -> R(d) = 1.0
        assert by_id["proc_full"].readiness_score == pytest.approx(1.0, abs=1e-9)
        assert by_id["proc_full"].owned_doc_ids == ["doc_id", "doc_birth"]
        assert by_id["proc_full"].missing_doc_ids == []

        # Verify exact Final(q, d) = 0.7 * norm_ir + 0.3 * R(d)
        # min_ir = 0.5, max_ir = 0.9, spread = 0.4
        assert by_id["proc_partial"].final_score == pytest.approx(
            0.7 * 1.0 + 0.3 * 0.5, abs=1e-9
        )
        assert by_id["proc_full"].final_score == pytest.approx(
            0.7 * 0.5 + 0.3 * 1.0, abs=1e-9
        )
        assert by_id["proc_empty_req"].final_score == pytest.approx(
            0.7 * 0.0 + 0.3 * 1.0, abs=1e-9
        )

    def test_hundred_percent_owned_ranks_higher_when_beta_positive(self) -> None:
        # doc_a has slightly higher IR score (0.80 vs 0.75) but 0% docs owned
        # doc_b has slightly lower IR score (0.75) but 100% docs owned -> overtakes doc_a
        doc_a = _make_doc("doc_a", "إجراء أ", "Proc A", ["doc_3", "doc_4"])
        doc_b = _make_doc("doc_b", "إجراء ب", "Proc B", ["doc_1", "doc_2"])
        doc_c = _make_doc("doc_c", "إجراء ج", "Proc C", ["doc_3"])

        wallet = {"doc_1", "doc_2"}
        results = [
            _make_result(doc_a, 0.80),
            _make_result(doc_b, 0.75),
            _make_result(doc_c, 0.50),
        ]

        reranked = apply_wallet_ranking(results, wallet, alpha=0.7, beta=0.3)
        # doc_b: norm_ir = (0.75 - 0.50)/0.30 = 5/6, R = 1.0 -> 0.7*(5/6) + 0.3 = 0.883333...
        # doc_a: norm_ir = 1.0, R = 0.0 -> 0.7
        assert [r.doc.doc_id for r in reranked] == ["doc_b", "doc_a", "doc_c"]
        assert reranked[0].final_score == pytest.approx(
            0.7 * (0.25 / 0.30) + 0.3 * 1.0, abs=1e-9
        )

    def test_alpha_one_beta_zero_preserves_pure_ir_order(self) -> None:
        doc_1 = _make_doc("doc_1", "إجراء 1", "Proc 1", ["req_missing_1", "req_missing_2"])
        doc_2 = _make_doc("doc_2", "إجراء 2", "Proc 2", ["req_owned_1"])
        doc_3 = _make_doc("doc_3", "إجراء 3", "Proc 3", ["req_owned_1"])

        # Pure IR order: doc_1 (0.95) > doc_2 (0.60) > doc_3 (0.30)
        results = [
            _make_result(doc_1, 0.95),
            _make_result(doc_2, 0.60),
            _make_result(doc_3, 0.30),
        ]
        reranked = apply_wallet_ranking(
            results,
            owned_doc_ids={"req_owned_1"},
            alpha=1.0,
            beta=0.0,
        )
        assert [r.doc.doc_id for r in reranked] == ["doc_1", "doc_2", "doc_3"]
        # Readiness metadata is still populated even when beta == 0.0
        assert reranked[0].readiness_score == 0.0
        assert reranked[1].readiness_score == 1.0

    def test_minmax_guard_d13_identical_positive_scores(self) -> None:
        # Boolean search results all have ir_score == 1.0 (max == min > 0 -> norm_ir = 1.0)
        doc_b = _make_doc("doc_b", "إجراء ب", "Proc B", ["doc_1"])
        doc_a = _make_doc("doc_a", "إجراء أ", "Proc A", ["doc_1", "doc_2"])

        results = [_make_result(doc_b, 1.0), _make_result(doc_a, 1.0)]
        reranked = apply_wallet_ranking(results, owned_doc_ids={"doc_1"}, alpha=0.7, beta=0.3)

        # doc_b: 0.7 * 1.0 + 0.3 * 1.0 = 1.0
        # doc_a: 0.7 * 1.0 + 0.3 * 0.5 = 0.85
        assert [r.doc.doc_id for r in reranked] == ["doc_b", "doc_a"]
        assert reranked[0].final_score == pytest.approx(1.0, abs=1e-9)
        assert reranked[1].final_score == pytest.approx(0.85, abs=1e-9)

    def test_minmax_guard_d13_identical_zero_scores(self) -> None:
        # max == min == 0.0 -> norm_ir = 0.0 (D13)
        doc_a = _make_doc("doc_a", "إجراء أ", "Proc A", ["doc_1"])
        doc_b = _make_doc("doc_b", "إجراء ب", "Proc B", ["doc_2"])

        results = [_make_result(doc_a, 0.0), _make_result(doc_b, 0.0)]
        reranked = apply_wallet_ranking(results, owned_doc_ids={"doc_1"}, alpha=0.7, beta=0.3)

        assert [r.doc.doc_id for r in reranked] == ["doc_a", "doc_b"]
        assert reranked[0].final_score == pytest.approx(0.3, abs=1e-9)
        assert reranked[1].final_score == pytest.approx(0.0, abs=1e-9)

    def test_minmax_guard_d13_single_result_and_empty_results(self) -> None:
        assert apply_wallet_ranking([], owned_doc_ids={"doc_1"}) == []

        doc_pos = _make_doc("doc_pos", "إجراء", "Proc", ["doc_1", "doc_2"])
        single_pos = apply_wallet_ranking(
            [_make_result(doc_pos, 0.42)],
            owned_doc_ids={"doc_1"},
            alpha=0.7,
            beta=0.3,
        )
        assert len(single_pos) == 1
        assert single_pos[0].final_score == pytest.approx(0.7 * 1.0 + 0.3 * 0.5, abs=1e-9)

        single_zero = apply_wallet_ranking(
            [_make_result(doc_pos, 0.0)],
            owned_doc_ids={"doc_1"},
            alpha=0.7,
            beta=0.3,
        )
        assert len(single_zero) == 1
        assert single_zero[0].final_score == pytest.approx(0.7 * 0.0 + 0.3 * 0.5, abs=1e-9)

    def test_tie_breaking_by_ascending_doc_id(self) -> None:
        doc_c = _make_doc("doc_c", "إجراء ج", "Proc C", ["doc_1"])
        doc_a = _make_doc("doc_a", "إجراء أ", "Proc A", ["doc_1"])
        doc_b = _make_doc("doc_b", "إجراء ب", "Proc B", ["doc_1"])

        results = [
            _make_result(doc_c, 1.0),
            _make_result(doc_a, 1.0),
            _make_result(doc_b, 1.0),
        ]
        reranked = apply_wallet_ranking(results, owned_doc_ids={"doc_1"}, alpha=0.7, beta=0.3)
        assert [r.doc.doc_id for r in reranked] == ["doc_a", "doc_b", "doc_c"]

    def test_end_to_end_bm25_and_wallet_blend(self, tmp_user_dir: Path) -> None:
        doc_1 = _make_doc("proc_1", "تأجيل التجنيد", "Military Postpone", ["doc_id", "doc_qayd"])
        doc_2 = _make_doc("proc_2", "تأجيل التجنيد للخارج", "Abroad Postpone", ["doc_id"])
        doc_3 = _make_doc("proc_3", "تأجيل الدراسة", "Study Postpone", ["doc_qayd"])
        docs_by_id = {"proc_1": doc_1, "proc_2": doc_2, "proc_3": doc_3}

        tokenized = {
            "proc_1": {"title": _index_tokens("تأجيل التجنيد")},
            "proc_2": {"title": _index_tokens("تأجيل التجنيد للخارج")},
            "proc_3": {"title": _index_tokens("تأجيل الدراسة")},
        }
        index = FakeInvertedIndex.from_tokens(tokenized, use_stemmer=False)

        wallet_path = user_data_path("wallet_state.json")
        save_wallet(wallet_path, {"doc_id"})
        loaded_wallet = load_wallet(wallet_path)

        bm25_results = search_bm25(
            "تأجيل التجنيد",
            index,
            docs_by_id,
            use_stemmer=False,
            expand_synonyms=False,
        )
        # Pure BM25 order: proc_1 > proc_2 > proc_3
        assert [r.doc.doc_id for r in bm25_results] == ["proc_1", "proc_2", "proc_3"]

        # With wallet={"doc_id"}, proc_2 has 100% readiness (R=1.0) vs proc_1 (R=0.5),
        # while proc_3 anchors min_ir so proc_2's high normalized IR (~0.92) lifts it to #1.
        blended = apply_wallet_ranking(bm25_results, loaded_wallet, alpha=0.7, beta=0.3)
        assert [r.doc.doc_id for r in blended] == ["proc_2", "proc_1", "proc_3"]