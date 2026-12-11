"""Tests for My Documents Wallet persistence and readiness re-ranking (Issue #9)
and recursive prerequisite DAG resolution with cycle protection (Issue #10).
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest

from core.models import (
    DocTaxonomyItem,
    PrerequisiteChain,
    ProcedureDoc,
    SearchResult,
    TraceStep,
)
from core.paths import user_data_path
from core.preprocessing import preprocess_text
from retrieval.prerequisite_resolver import (
    resolve_prerequisite_chain,
    trace_prerequisite_chain,
)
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


# =========================================================================== #
# Issue #10: Recursive Prerequisite Resolver & Cycle Protection Tests         #
# =========================================================================== #
@pytest.fixture
def branching_chain_fixture() -> tuple[
    ProcedureDoc, dict[str, DocTaxonomyItem], dict[str, ProcedureDoc]
]:
    """Construct a multi-hop branching procedure graph where critical != sequential days.

    Graph:
      proc_target (5 days, 100 EGP) requires:
        - doc_branch_a -> produced by proc_branch_a (6 days, 80 EGP) -> requires:
            - doc_leaf_manual (produced_by_proc_id=None -> 0 days, 0 EGP)
        - doc_branch_b -> produced by proc_branch_b (3 days, 40 EGP) -> requires:
            - doc_sub_b -> produced by proc_sub_b (2 days, 25 EGP)

    Branch A depth = 6 days.
    Branch B depth = 3 + 2 = 5 days.
    Critical-path days = 5 + max(6, 5) = 11 days.
    Sequential days    = 5 + 6 + 3 + 2 = 16 days.
    Total fees         = 100 + 80 + 40 + 25 = 245.0 EGP.
    Missing docs       = 4 (doc_leaf_manual, doc_branch_a, doc_sub_b, doc_branch_b).
    """
    taxonomy = {
        "doc_branch_a": DocTaxonomyItem(
            doc_id="doc_branch_a",
            name_ar="شهادة قيد جامعي",
            name_en="University Enrollment Certificate",
            aliases=["اثبات قيد"],
            produced_by_proc_id="proc_branch_a",
        ),
        "doc_leaf_manual": DocTaxonomyItem(
            doc_id="doc_leaf_manual",
            name_ar="صورة شخصية حديثة",
            name_en="Recent Personal Photo",
            aliases=["صور شخصية"],
            produced_by_proc_id=None,
        ),
        "doc_branch_b": DocTaxonomyItem(
            doc_id="doc_branch_b",
            name_ar="فيش وتشبيه",
            name_en="Criminal Record Certificate",
            aliases=["صحيفة الحالة الجنائية"],
            produced_by_proc_id="proc_branch_b",
        ),
        "doc_sub_b": DocTaxonomyItem(
            doc_id="doc_sub_b",
            name_ar="بطاقة رقم قومي سارية",
            name_en="Valid National ID",
            aliases=["بطاقة"],
            produced_by_proc_id="proc_sub_b",
        ),
    }

    proc_target = ProcedureDoc(
        doc_id="proc_target",
        title_ar="تأجيل التجنيد للطلاب",
        title_en="Student Military Postponement",
        authority="إدارة التجنيد والتعبئة",
        processing_days=5,
        fee_egp=100.0,
        required_doc_ids=["doc_branch_a", "doc_branch_b"],
    )
    proc_branch_a = ProcedureDoc(
        doc_id="proc_branch_a",
        title_ar="استخراج شهادة قيد",
        title_en="Issue University Enrollment Certificate",
        authority="شئون الطلاب",
        processing_days=6,
        fee_egp=80.0,
        required_doc_ids=["doc_leaf_manual"],
    )
    proc_branch_b = ProcedureDoc(
        doc_id="proc_branch_b",
        title_ar="استخراج صحيفة الحالة الجنائية",
        title_en="Issue Criminal Record",
        authority="وزارة الداخلية",
        processing_days=3,
        fee_egp=40.0,
        required_doc_ids=["doc_sub_b"],
    )
    proc_sub_b = ProcedureDoc(
        doc_id="proc_sub_b",
        title_ar="تجديد بطاقة الرقم القومي",
        title_en="Renew National ID Card",
        authority="الأحوال المدنية",
        processing_days=2,
        fee_egp=25.0,
        required_doc_ids=[],
    )

    docs_by_id = {
        proc_target.doc_id: proc_target,
        proc_branch_a.doc_id: proc_branch_a,
        proc_branch_b.doc_id: proc_branch_b,
        proc_sub_b.doc_id: proc_sub_b,
    }
    return proc_target, taxonomy, docs_by_id


class TestPrerequisiteResolver:
    """Comprehensive tests for Issue #10 recursive prerequisite resolution."""

    def test_toy_corpus_military_postponement_golden_chain(
        self,
        toy_docs: list[ProcedureDoc],
        toy_taxonomy: dict[str, DocTaxonomyItem],
    ) -> None:
        docs_by_id = {doc.doc_id: doc for doc in toy_docs}
        military_proc = next(
            doc
            for doc in toy_docs
            if ("تأجيل" in doc.title_ar and "تجنيد" in doc.title_ar)
            or "postpone" in doc.title_en.lower()
            or "military" in doc.title_en.lower()
        )

        chain = resolve_prerequisite_chain(
            military_proc,
            owned_doc_ids=set(),
            taxonomy=toy_taxonomy,
            docs_by_id=docs_by_id,
        )

        assert isinstance(chain, PrerequisiteChain)
        assert chain.target_doc_id == military_proc.doc_id
        assert chain.ordered_proc_ids[-1] == military_proc.doc_id
        assert chain.total_estimated_days == 17
        assert chain.total_sequential_days == 18
        assert chain.total_estimated_fee_egp == pytest.approx(215.0, abs=1e-9)
        assert chain.total_missing_docs == 6
        assert len(chain.missing_doc_ids) == 6
        assert chain.cycle_detected is False
        assert chain.warnings == []

    def test_branching_chain_topological_order_and_d10_totals(
        self,
        branching_chain_fixture: tuple[
            ProcedureDoc, dict[str, DocTaxonomyItem], dict[str, ProcedureDoc]
        ],
    ) -> None:
        target, taxonomy, docs_by_id = branching_chain_fixture
        chain = resolve_prerequisite_chain(
            target, owned_doc_ids=set(), taxonomy=taxonomy, docs_by_id=docs_by_id
        )

        # Topological order: prerequisites before dependents, target strictly last
        order = chain.ordered_proc_ids
        assert order[-1] == "proc_target"
        assert order.index("proc_sub_b") < order.index("proc_branch_b")
        assert order.index("proc_branch_a") < order.index("proc_target")
        assert order.index("proc_branch_b") < order.index("proc_target")
        assert set(order) == {
            "proc_branch_a",
            "proc_sub_b",
            "proc_branch_b",
            "proc_target",
        }

        # D10 totals: critical path (11) != sequential sum (16)
        assert chain.total_estimated_days == 11
        assert chain.total_sequential_days == 16
        assert chain.total_estimated_fee_egp == pytest.approx(245.0, abs=1e-9)
        assert chain.total_missing_docs == 4
        assert set(chain.missing_doc_ids) == {
            "doc_leaf_manual",
            "doc_branch_a",
            "doc_sub_b",
            "doc_branch_b",
        }
        assert chain.cycle_detected is False
        assert chain.warnings == []

        # Manual leaf document (produced_by_proc_id=None) appears in tree without breaking totals
        node_a = next(n for n in chain.tree if n.doc_id == "doc_branch_a")
        assert len(node_a.children) == 1
        leaf_node = node_a.children[0]
        assert leaf_node.doc_id == "doc_leaf_manual"
        assert leaf_node.produced_by_proc_id is None
        assert leaf_node.owned is False
        assert leaf_node.children == []

    def test_owned_documents_prune_subtrees_and_reduce_totals(
        self,
        branching_chain_fixture: tuple[
            ProcedureDoc, dict[str, DocTaxonomyItem], dict[str, ProcedureDoc]
        ],
    ) -> None:
        target, taxonomy, docs_by_id = branching_chain_fixture
        # Owning doc_branch_b prunes proc_branch_b AND its child proc_sub_b
        chain = resolve_prerequisite_chain(
            target,
            owned_doc_ids={"doc_branch_b"},
            taxonomy=taxonomy,
            docs_by_id=docs_by_id,
        )

        node_b = next(n for n in chain.tree if n.doc_id == "doc_branch_b")
        assert node_b.owned is True
        assert node_b.children == []

        assert chain.ordered_proc_ids == ["proc_branch_a", "proc_target"]
        assert set(chain.missing_doc_ids) == {"doc_leaf_manual", "doc_branch_a"}
        assert chain.total_missing_docs == 2
        assert chain.total_estimated_days == 5 + 6  # 11
        assert chain.total_sequential_days == 5 + 6  # 11
        assert chain.total_estimated_fee_egp == pytest.approx(180.0, abs=1e-9)

    def test_cycle_protection_sets_flag_and_warning_without_recursion_error(
        self,
    ) -> None:
        # Cycle: proc_1 -> doc_2 -> proc_2 -> doc_1 -> proc_1
        taxonomy = {
            "doc_1": DocTaxonomyItem(
                doc_id="doc_1",
                name_ar="مستند 1",
                name_en="Doc 1",
                produced_by_proc_id="proc_1",
            ),
            "doc_2": DocTaxonomyItem(
                doc_id="doc_2",
                name_ar="مستند 2",
                name_en="Doc 2",
                produced_by_proc_id="proc_2",
            ),
        }
        proc_1 = ProcedureDoc(
            doc_id="proc_1",
            title_ar="إجراء 1",
            title_en="Proc 1",
            authority="Authority",
            processing_days=4,
            fee_egp=50.0,
            required_doc_ids=["doc_2"],
        )
        proc_2 = ProcedureDoc(
            doc_id="proc_2",
            title_ar="إجراء 2",
            title_en="Proc 2",
            authority="Authority",
            processing_days=3,
            fee_egp=30.0,
            required_doc_ids=["doc_1"],
        )
        docs_by_id = {"proc_1": proc_1, "proc_2": proc_2}

        chain = resolve_prerequisite_chain(
            proc_1, owned_doc_ids=set(), taxonomy=taxonomy, docs_by_id=docs_by_id
        )

        assert chain.cycle_detected is True
        assert len(chain.warnings) >= 1
        assert any("cycle" in w.lower() for w in chain.warnings)
        assert chain.ordered_proc_ids == ["proc_2", "proc_1"]
        assert chain.total_estimated_days == 7
        assert chain.total_sequential_days == 7
        assert chain.total_estimated_fee_egp == pytest.approx(80.0, abs=1e-9)

        doc_2_node = chain.tree[0]
        assert doc_2_node.cycle_detected is False
        assert len(doc_2_node.children) == 1
        assert doc_2_node.children[0].doc_id == "doc_1"
        assert doc_2_node.children[0].cycle_detected is True

    def test_diamond_dag_deduplicates_shared_procedures_without_false_cycle(
        self,
    ) -> None:
        # Diamond: target -> (doc_a -> proc_a, doc_b -> proc_b) -> both need doc_shared -> proc_shared
        taxonomy = {
            "doc_a": DocTaxonomyItem("doc_a", "أ", "A", [], "proc_a"),
            "doc_b": DocTaxonomyItem("doc_b", "ب", "B", [], "proc_b"),
            "doc_shared": DocTaxonomyItem("doc_shared", "مشترك", "Shared", [], "proc_shared"),
        }
        proc_target = ProcedureDoc(
            doc_id="proc_target",
            title_ar="الهدف",
            title_en="Target",
            authority="Auth",
            processing_days=2,
            fee_egp=50.0,
            required_doc_ids=["doc_a", "doc_b"],
        )
        proc_a = ProcedureDoc(
            doc_id="proc_a",
            title_ar="أ",
            title_en="Proc A",
            authority="Auth",
            processing_days=5,
            fee_egp=40.0,
            required_doc_ids=["doc_shared"],
        )
        proc_b = ProcedureDoc(
            doc_id="proc_b",
            title_ar="ب",
            title_en="Proc B",
            authority="Auth",
            processing_days=2,
            fee_egp=30.0,
            required_doc_ids=["doc_shared"],
        )
        proc_shared = ProcedureDoc(
            doc_id="proc_shared",
            title_ar="مشترك",
            title_en="Proc Shared",
            authority="Auth",
            processing_days=3,
            fee_egp=20.0,
            required_doc_ids=[],
        )
        docs_by_id = {
            "proc_target": proc_target,
            "proc_a": proc_a,
            "proc_b": proc_b,
            "proc_shared": proc_shared,
        }

        chain = resolve_prerequisite_chain(
            proc_target, owned_doc_ids=set(), taxonomy=taxonomy, docs_by_id=docs_by_id
        )

        assert chain.cycle_detected is False
        assert chain.warnings == []
        assert chain.ordered_proc_ids.count("proc_shared") == 1
        assert chain.ordered_proc_ids.index("proc_shared") < chain.ordered_proc_ids.index("proc_a")
        assert chain.ordered_proc_ids.index("proc_shared") < chain.ordered_proc_ids.index("proc_b")
        assert chain.ordered_proc_ids[-1] == "proc_target"
        assert chain.total_missing_docs == 3
        # Critical path: 2 (target) + max(5 + 3, 2 + 3) = 10
        assert chain.total_estimated_days == 10
        # Sequential sum of distinct procedures: 2 + 5 + 2 + 3 = 12
        assert chain.total_sequential_days == 12
        # Fees of distinct procedures: 50 + 40 + 30 + 20 = 140.0
        assert chain.total_estimated_fee_egp == pytest.approx(140.0, abs=1e-9)

    def test_unknown_document_and_missing_producer_handled_with_warnings(self) -> None:
        taxonomy = {
            "doc_dangling_proc": DocTaxonomyItem(
                doc_id="doc_dangling_proc",
                name_ar="مستند",
                name_en="Dangling Producer Doc",
                produced_by_proc_id="proc_nonexistent",
            )
        }
        target = ProcedureDoc(
            doc_id="proc_target",
            title_ar="إجراء",
            title_en="Target",
            authority="Auth",
            processing_days=1,
            fee_egp=10.0,
            required_doc_ids=["doc_unknown_in_tax", "doc_dangling_proc"],
        )

        chain = resolve_prerequisite_chain(
            target,
            owned_doc_ids=set(),
            taxonomy=taxonomy,
            docs_by_id={"proc_target": target},
        )

        assert chain.cycle_detected is False
        assert len(chain.warnings) == 2
        assert chain.total_missing_docs == 2
        assert chain.ordered_proc_ids == ["proc_target"]
        assert chain.total_estimated_days == 1
        assert chain.total_sequential_days == 1
        assert chain.total_estimated_fee_egp == pytest.approx(10.0, abs=1e-9)

    def test_trace_prerequisite_chain_emits_sequential_trace_steps(
        self,
        branching_chain_fixture: tuple[
            ProcedureDoc, dict[str, DocTaxonomyItem], dict[str, ProcedureDoc]
        ],
    ) -> None:
        target, taxonomy, docs_by_id = branching_chain_fixture
        steps = list(
            trace_prerequisite_chain(
                target,
                owned_doc_ids={"doc_branch_b"},
                taxonomy=taxonomy,
                docs_by_id=docs_by_id,
            )
        )

        assert len(steps) >= 4
        assert all(isinstance(step, TraceStep) for step in steps)
        assert [step.step_index for step in steps] == list(range(len(steps)))
        assert steps[0].stage == "init"
        assert steps[-1].stage == "aggregate_totals"
        assert steps[-1].payload["total_estimated_days"] == 11
        assert steps[-1].payload["total_sequential_days"] == 11
        assert steps[-1].payload["total_missing_docs"] == 2