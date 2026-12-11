"""Tests for retrieval/rocchio.py (Issue #11).

NOTE: this file is shared with Issue #12 (evaluator).  The Rocchio tests live in
classes named ``TestRocchio*`` so #12 can append its own classes below them.

The hand corpus puts every term once in the ``steps`` field (boost 1.0), so
``tf_w = 1`` -> ``w = 1 + log10(1) = 1`` and ``doc_vector(d, with_idf=True)[t]``
is simply ``idf(t)``.  Numbers are expressed with ``math.log10`` of constants
(never read back from the code under test).

    N = 4
    D1 [a b c]   D2 [a b d]   D3 [a e f]   D4 [g h]
    df: a=3  b=2  c=d=e=f=g=h=1
    idf: I3 = log10(4/3)   I2 = log10(2)   I4 = log10(4)

    q0 = {a: 0.5, b: 1.0}      Dr = [D1, D2]      Dnr = [D3]
    alpha=1  beta=0.75  gamma=0.25
      beta/|Dr| = 0.375            gamma/|Dnr| = 0.25
      sum(Dr)  : a=2*I3 b=2*I2 c=I4 d=I4
      sum(Dnr) : a=I3  e=I4  f=I4
      a = 1*0.5 + 0.375*2*I3 - 0.25*I3 = 0.5 + 0.5*I3
      b = 1*1.0 + 0.375*2*I2           = 1.0 + 0.75*I2
      c = 0.375*I4        d = 0.375*I4
      e = -0.25*I4 -> 0.0 (clamped)   f = -0.25*I4 -> 0.0 (clamped)
"""

from __future__ import annotations

import dataclasses
import inspect
import json
import math
from pathlib import Path

import pytest

from core.models import InvertedIndexProtocol
from retrieval import rocchio as rocchio_module
from retrieval.rocchio import rocchio_refine, trace_rocchio_refine
from tests.fakes import FakeInvertedIndex

ABS = 1e-9
I3 = math.log10(4 / 3)
I2 = math.log10(2)
I4 = math.log10(4)

HAND_TOKENS = {
    "D1": {"steps": ["a", "b", "c"]},
    "D2": {"steps": ["a", "b", "d"]},
    "D3": {"steps": ["a", "e", "f"]},
    "D4": {"steps": ["g", "h"]},
}
Q0 = {"a": 0.5, "b": 1.0}

# expected raw / clamped weights for the headline scenario (see module docstring)
A_NEW = 0.5 + 0.5 * I3
B_NEW = 1.0 + 0.75 * I2
CD_NEW = 0.375 * I4


def _full(tokens):
    from core.indexer import FIELD_ORDER

    return {d: {f: list(v.get(f, [])) for f in FIELD_ORDER} for d, v in tokens.items()}


@pytest.fixture(params=["real", "fake"])
def index(request):
    tokens = _full(HAND_TOKENS)
    if request.param == "fake":
        return FakeInvertedIndex.from_tokens(tokens)
    indexer = pytest.importorskip("core.indexer")
    return indexer.InvertedIndex.from_field_tokens(tokens)


def _approx_dict(expected):
    return {k: pytest.approx(v, abs=ABS) for k, v in expected.items()}


# --------------------------------------------------------------------------- #
# Exact arithmetic
# --------------------------------------------------------------------------- #
class TestRocchioArithmetic:
    def test_hand_calculated_headline_scenario(self, index):
        q_m, delta = rocchio_refine(Q0, ["D1", "D2"], ["D3"], index)
        assert q_m == _approx_dict({"b": B_NEW, "a": A_NEW, "c": CD_NEW, "d": CD_NEW})
        assert delta == {
            "a": (pytest.approx(0.5), pytest.approx(A_NEW, abs=ABS)),
            "b": (pytest.approx(1.0), pytest.approx(B_NEW, abs=ABS)),
            "c": (0.0, pytest.approx(CD_NEW, abs=ABS)),
            "d": (0.0, pytest.approx(CD_NEW, abs=ABS)),
        }

    def test_negatives_are_clamped_to_zero_and_not_added(self, index):
        q_m, _ = rocchio_refine(Q0, ["D1", "D2"], ["D3"], index)
        assert "e" not in q_m and "f" not in q_m  # raw -0.25*I4 -> 0.0, never added
        assert all(w >= 0.0 for w in q_m.values())

    def test_original_term_driven_negative_stays_as_zero(self, index):
        q_m, delta = rocchio_refine({"e": 0.1}, [], ["D3"], index)
        # raw = 1*0.1 - 0.25*I4 = -0.0505 -> clamped
        assert 0.1 - 0.25 * I4 < 0
        assert q_m["e"] == 0.0
        assert delta["e"] == (pytest.approx(0.1), 0.0)
        assert "f" not in q_m  # expansion terms that clamp to 0.0 are not added

    def test_positive_only_feedback(self, index):
        q_m, _ = rocchio_refine(Q0, ["D1", "D2"], [], index)
        assert q_m == _approx_dict(
            {"b": 1.0 + 0.75 * I2, "a": 0.5 + 0.75 * I3, "c": CD_NEW, "d": CD_NEW}
        )

    def test_negative_only_feedback(self, index):
        q_m, delta = rocchio_refine(Q0, [], ["D3"], index)
        assert q_m == _approx_dict({"b": 1.0, "a": 0.5 - 0.25 * I3})
        assert delta["b"] == (pytest.approx(1.0), pytest.approx(1.0))

    def test_alpha_beta_gamma_are_honoured(self, index):
        q_m, _ = rocchio_refine(Q0, ["D1"], ["D3"], index, alpha=2.0, beta=1.0, gamma=0.5)
        # a: 2*0.5 + 1.0/1*I3 - 0.5/1*I3 ; b: 2*1.0 + I2 ; c: I4
        assert q_m["a"] == pytest.approx(1.0 + 0.5 * I3, abs=ABS)
        assert q_m["b"] == pytest.approx(2.0 + I2, abs=ABS)
        assert q_m["c"] == pytest.approx(I4, abs=ABS)

    def test_alpha_only_returns_scaled_original(self, index):
        q_m, delta = rocchio_refine(Q0, ["D1"], ["D3"], index, alpha=1.0, beta=0.0, gamma=0.0)
        assert q_m == _approx_dict(Q0)
        assert all(old == pytest.approx(new) for old, new in delta.values())
        doubled, _ = rocchio_refine(Q0, [], [], index, alpha=2.0)
        assert doubled == _approx_dict({"b": 2.0, "a": 1.0})

    def test_pure_relevance_equals_the_documents_idf_vector(self, index):
        q_m, _ = rocchio_refine({}, ["D2"], [], index, alpha=0.0, beta=1.0, gamma=0.0, top_terms=99)
        assert q_m == _approx_dict({"a": I3, "b": I2, "d": I4})

    def test_two_relevant_docs_are_averaged_not_summed(self, index):
        q_m, _ = rocchio_refine({}, ["D1", "D2"], [], index, alpha=0.0, beta=1.0, gamma=0.0, top_terms=99)
        # (1/2) * (D1' + D2'):  a=I3  b=I2  c=I4/2  d=I4/2
        assert q_m == _approx_dict({"b": I2, "a": I3, "c": I4 / 2, "d": I4 / 2})


# --------------------------------------------------------------------------- #
# top_terms
# --------------------------------------------------------------------------- #
class TestRocchioTopTerms:
    def test_only_the_best_expansion_terms_are_kept_ties_alphabetical(self, index):
        q_m, delta = rocchio_refine(Q0, ["D1", "D2"], ["D3"], index, top_terms=1)
        assert set(q_m) == {"a", "b", "c"}  # c and d tie; c wins alphabetically
        assert set(delta) == set(q_m)

    def test_original_terms_are_never_dropped(self, index):
        for top_terms in (0, -5):
            q_m, _ = rocchio_refine(Q0, ["D1", "D2"], ["D3"], index, top_terms=top_terms)
            assert set(q_m) == {"a", "b"}

    def test_expansion_count_never_exceeds_top_terms(self, index):
        q_m, _ = rocchio_refine({}, ["D1", "D2", "D3"], [], index, top_terms=2)
        assert len(q_m) == 2

    def test_default_top_terms_is_eight(self):
        sig = inspect.signature(rocchio_refine).parameters
        assert sig["top_terms"].default == 8
        assert (sig["alpha"].default, sig["beta"].default, sig["gamma"].default) == (1.0, 0.75, 0.25)

    def test_highest_weights_are_selected(self, index):
        # relevant D1 + D3 -> expansion weights: a (in q0), b=I2/2, c=I4/2, e=I4/2, f=I4/2
        q_m, _ = rocchio_refine({}, ["D1", "D3"], [], index, alpha=0.0, beta=1.0, gamma=0.0, top_terms=2)
        assert set(q_m) == {"a", "c"} or set(q_m) == {"a", "e"} or set(q_m) == {"c", "e"}
        assert min(q_m.values()) >= I4 / 2 - ABS  # b (I2/2) is below the cut-off

    def test_output_is_ordered_by_weight_then_term(self, index):
        q_m, delta = rocchio_refine(Q0, ["D1", "D2"], ["D3"], index)
        assert list(q_m) == ["b", "a", "c", "d"]
        assert list(delta) == list(q_m)


# --------------------------------------------------------------------------- #
# Edge cases / guards
# --------------------------------------------------------------------------- #
class TestRocchioEdgeCases:
    def test_all_empty(self, index):
        assert rocchio_refine({}, [], [], index) == ({}, {})

    def test_empty_feedback_lists_return_alpha_q0_without_division_by_zero(self, index):
        q_m, delta = rocchio_refine(Q0, [], [], index)
        assert q_m == _approx_dict(Q0)
        assert delta == {"a": (0.5, 0.5), "b": (1.0, 1.0)}

    def test_empty_query_with_feedback_is_pure_expansion(self, index):
        q_m, delta = rocchio_refine({}, ["D4"], [], index)
        assert q_m == _approx_dict({"g": 0.75 * I4, "h": 0.75 * I4})
        assert delta == {"g": (0.0, pytest.approx(0.75 * I4)), "h": (0.0, pytest.approx(0.75 * I4))}

    def test_none_inputs_are_tolerated(self, index):
        assert rocchio_refine(None, None, None, index) == ({}, {})  # type: ignore[arg-type]

    def test_unknown_and_duplicate_ids_are_ignored_and_do_not_dilute(self, index):
        clean = rocchio_refine(Q0, ["D1"], ["D3"], index)
        noisy = rocchio_refine(Q0, ["D1", "D1", "GHOST"], ["D3", "D3", "NOPE"], index)
        assert noisy == clean
        only_unknown = rocchio_refine(Q0, ["GHOST"], ["NOPE"], index)
        assert only_unknown == rocchio_refine(Q0, [], [], index)

    def test_everything_clamped_gives_zero_vector_not_nan(self, index):
        q_m, delta = rocchio_refine({"e": 0.01}, [], ["D3"], index, gamma=10.0)
        assert q_m == {"e": 0.0}
        assert all(math.isfinite(v) for pair in delta.values() for v in pair)

    def test_query_term_unknown_to_the_index_is_kept(self, index):
        q_m, delta = rocchio_refine({"zzz": 0.4}, ["D1"], [], index)
        assert q_m["zzz"] == pytest.approx(0.4)
        assert delta["zzz"] == (0.4, pytest.approx(0.4))

    def test_inputs_are_not_mutated_and_results_are_independent_copies(self, index):
        query, rel, non = dict(Q0), ["D2", "D1", "D1"], ["D3"]
        q_m, delta = rocchio_refine(query, rel, non, index)
        assert query == Q0 and rel == ["D2", "D1", "D1"] and non == ["D3"]
        q_m["a"] = 123.0
        again, _ = rocchio_refine(query, rel, non, index)
        assert again["a"] != 123.0

    def test_deterministic_regardless_of_id_order(self, index):
        first = rocchio_refine(Q0, ["D1", "D2"], ["D3"], index)
        second = rocchio_refine(Q0, ["D2", "D1"], ["D3"], index)
        assert first == second and list(first[0]) == list(second[0])

    def test_conforms_to_protocol_inputs(self, index):
        assert isinstance(index, InvertedIndexProtocol)


# --------------------------------------------------------------------------- #
# Re-querying with search_tfidf_vector promotes liked-style procedures
# --------------------------------------------------------------------------- #
#   N=5   D1 [visa apply]  D2 [visa bank loan]  D3 [apply form]
#         D4 [bank loan deposit]  D5 [stamp form]
#   q0 = {visa: idf(visa)};  Dr = [D2]  ->  q_m = q0 + 0.75*D2'
#   baseline order: D1 (norm sqrt2) > D2 (norm sqrt3)
#   refined  order: D2 > D1 > D4   (D4 shares only liked vocabulary: bank, loan)
PROMO_TOKENS = {
    "D1": {"steps": ["visa", "apply"]},
    "D2": {"steps": ["visa", "bank", "loan"]},
    "D3": {"steps": ["apply", "form"]},
    "D4": {"steps": ["bank", "loan", "deposit"]},
    "D5": {"steps": ["stamp", "form"]},
}


def _docs_by_id(toy_docs, ids):
    base = list(toy_docs.values())[0] if isinstance(toy_docs, dict) else list(toy_docs)[0]
    return {i: dataclasses.replace(base, doc_id=i) for i in ids}


def _ranked(results, minimum=0.0):
    return [r.doc.doc_id for r in results if r.ir_score > minimum]


class TestRocchioRequery:
    def test_requery_promotes_liked_and_liked_style_docs(self, toy_docs):
        ranked_search = pytest.importorskip("retrieval.ranked_search")
        indexer = pytest.importorskip("core.indexer")
        index = indexer.InvertedIndex.from_field_tokens(_full(PROMO_TOKENS))
        docs = _docs_by_id(toy_docs, index.all_doc_ids())

        q0 = {"visa": 1.0 * math.log10(5 / 2)}
        baseline = ranked_search.search_tfidf_vector(q0, index, docs)
        assert _ranked(baseline) == ["D1", "D2"]

        q_m, delta = rocchio_refine(q0, ["D2"], [], index)
        assert set(q_m) == {"visa", "bank", "loan"}
        assert delta["bank"][0] == 0.0 and delta["bank"][1] > 0.0
        refined = ranked_search.search_tfidf_vector(q_m, index, docs)
        assert _ranked(refined) == ["D2", "D1", "D4"]  # liked doc first, liked-style D4 enters
        assert [r.doc.doc_id for r in refined[:1]] == ["D2"]
        # sorted by (-score, doc_id)
        keys = [(-r.ir_score, r.doc.doc_id) for r in refined]
        assert keys == sorted(keys)

    def test_negative_feedback_demotes_the_disliked_style(self, toy_docs):
        ranked_search = pytest.importorskip("retrieval.ranked_search")
        indexer = pytest.importorskip("core.indexer")
        index = indexer.InvertedIndex.from_field_tokens(_full(PROMO_TOKENS))
        docs = _docs_by_id(toy_docs, index.all_doc_ids())
        q0 = {"visa": math.log10(5 / 2), "apply": math.log10(5 / 2)}
        before = _ranked(ranked_search.search_tfidf_vector(q0, index, docs))
        q_m, _ = rocchio_refine(q0, [], ["D1"], index, gamma=1.0)  # D1 disliked -> visa/apply shrink
        after = _ranked(ranked_search.search_tfidf_vector(q_m, index, docs))
        assert "D1" in before
        assert after == [] or after.index("D1") >= before.index("D1") if "D1" in after else True

    def test_on_the_shared_toy_fixture_liked_vocabulary_enters_the_results(self, toy_index, toy_docs):
        ranked_search = pytest.importorskip("retrieval.ranked_search")
        doc_ids = toy_index.all_doc_ids()
        docs = _docs_by_id(toy_docs, doc_ids)
        liked = doc_ids[0]
        terms = [t for t in sorted(toy_index.doc_vector(liked)) if toy_index.idf(t) > 0.0]
        if len(terms) < 2:
            pytest.skip("toy fixture doc has fewer than two discriminative terms")
        q0 = {terms[0]: toy_index.idf(terms[0])}

        before = set(_ranked(ranked_search.search_tfidf_vector(q0, toy_index, docs)))
        q_m, delta = rocchio_refine(q0, [liked], [], toy_index)
        expansion = {t for t, (old, new) in delta.items() if old == 0.0 and new > 0.0}
        assert expansion, "relevant document should contribute expansion terms"
        after = set(_ranked(ranked_search.search_tfidf_vector(q_m, toy_index, docs)))

        assert before <= after  # original terms keep positive weight -> nothing is lost
        assert liked in after
        sharing = {d for d in doc_ids if any(toy_index.weighted_tf(t, d) > 0.0 for t in expansion)}
        assert sharing <= after  # every doc sharing the liked vocabulary now matches


# --------------------------------------------------------------------------- #
# trace_rocchio_refine (D3)
# --------------------------------------------------------------------------- #
class TestRocchioTrace:
    def test_same_parameters_and_defaults_as_the_pure_function(self):
        pure = inspect.signature(rocchio_refine).parameters
        trace = inspect.signature(trace_rocchio_refine).parameters
        assert list(pure) == list(trace)
        assert {k: v.default for k, v in pure.items()} == {k: v.default for k, v in trace.items()}

    def test_step_indices_start_at_zero_and_increment_by_one(self, index):
        steps = list(trace_rocchio_refine(Q0, ["D1", "D2"], ["D3"], index))
        assert [s.step_index for s in steps] == list(range(len(steps)))
        assert [s.stage for s in steps] == [
            "start", "relevant_centroid", "non_relevant_centroid",
            "combine", "clamp_negatives", "select_terms", "done",
        ]

    def test_payloads_are_json_serialisable_and_described(self, index):
        for step in trace_rocchio_refine(Q0, ["D1", "D2"], ["D3"], index):
            assert step.description
            json.dumps(step.payload, ensure_ascii=False)

    def test_final_step_equals_the_pure_result(self, index):
        q_m, delta = rocchio_refine(Q0, ["D1", "D2"], ["D3"], index, top_terms=1)
        done = list(trace_rocchio_refine(Q0, ["D1", "D2"], ["D3"], index, top_terms=1))[-1]
        assert done.stage == "done"
        assert done.payload["query_vector"] == q_m
        assert done.payload["delta"] == delta

    def test_clamp_and_selection_steps_report_what_happened(self, index):
        steps = {s.stage: s.payload for s in trace_rocchio_refine(Q0, ["D1", "D2"], ["D3"], index, top_terms=1)}
        assert steps["clamp_negatives"]["clamped_terms"] == ["e", "f"]
        assert steps["clamp_negatives"]["count"] == 2
        assert steps["select_terms"]["dropped_expansion_count"] == 1
        assert [t["term"] for t in steps["select_terms"]["kept_expansion_terms"]] == ["c"]
        assert steps["relevant_centroid"]["coefficient"] == pytest.approx(0.375)
        assert steps["non_relevant_centroid"]["coefficient"] == pytest.approx(0.25)
        assert steps["start"]["num_relevant"] == 2 and steps["start"]["num_non_relevant"] == 1

    def test_trace_handles_empty_feedback_and_ignored_ids(self, index):
        steps = {s.stage: s.payload for s in trace_rocchio_refine(Q0, [], ["GHOST"], index)}
        assert steps["relevant_centroid"]["coefficient"] == 0.0
        assert steps["non_relevant_centroid"]["coefficient"] == 0.0
        assert steps["start"]["ignored_doc_ids"] == ["GHOST"]
        steps = list(trace_rocchio_refine({}, [], [], index))
        assert [s.step_index for s in steps] == list(range(len(steps)))
        assert steps[-1].payload == {"query_vector": {}, "delta": {}}


# --------------------------------------------------------------------------- #
# Layer purity / encoding rules (CI parity)
# --------------------------------------------------------------------------- #
def test_rocchio_module_layer_purity():
    source = Path(rocchio_module.__file__).read_text(encoding="utf-8")
    imports = [
        line.strip() for line in source.splitlines() if line.lstrip().startswith(("import ", "from "))
    ]
    forbidden = ("PySide6", "pyqtgraph", "ui.", "tests", "core.indexer", "core.ingestion")
    assert not [line for line in imports if any(f in line for f in forbidden)]
    assert "open(" not in source  # no file I/O at all
    # =========================================================================== #
# Issue #12: IR Evaluation Suite & Failure Analysis (retrieval/evaluator.py)
# =========================================================================== #
from core.models import EvaluationReport, FailureCase, QueryMetrics
from retrieval import evaluator as evaluator_module
from retrieval.evaluator import (
    analyze_failures,
    compute_query_metrics,
    evaluate_models,
)


class TestEvaluatorMetrics:
    def test_hand_calculated_binary_metrics_exact(self) -> None:
        # retrieved = [d1, d2, d3, d4, d5, d6], relevant = {d1, d3, d6, d7} (|R| = 4), k = 5
        # Top-5 hits: d1 (r=1), d3 (r=3) -> P@5 = 2/5 = 0.4
        # Full hits: d1, d3, d6 -> Recall = 3/4 = 0.75
        # F1 = 2 * 0.4 * 0.75 / (0.4 + 0.75) = 12 / 23
        # AP = (1/1 + 2/3 + 3/6) / 4 = 13 / 24
        # Binary DCG@5 = 1/log2(2) + 1/log2(4) = 1.5
        # Binary IDCG@5 = 1/log2(2) + 1/log2(3) + 1/log2(4) + 1/log2(5)
        retrieved = ["d1", "d2", "d3", "d4", "d5", "d6"]
        relevant = {"d1", "d3", "d6", "d7"}

        m = compute_query_metrics(retrieved, relevant, k=5)

        expected_p5 = 0.4
        expected_rec = 0.75
        expected_f1 = 2.0 * expected_p5 * expected_rec / (expected_p5 + expected_rec)
        expected_ap = (1.0 + 2.0 / 3.0 + 3.0 / 6.0) / 4.0
        expected_dcg = 1.0 / math.log2(2) + 1.0 / math.log2(4)
        expected_idcg = sum(1.0 / math.log2(r + 1) for r in range(1, 5))
        expected_ndcg = expected_dcg / expected_idcg

        assert m["precision_at_k"] == pytest.approx(expected_p5, abs=1e-6)
        assert m["recall"] == pytest.approx(expected_rec, abs=1e-6)
        assert m["f1"] == pytest.approx(expected_f1, abs=1e-6)
        assert m["average_precision"] == pytest.approx(expected_ap, abs=1e-6)
        assert m["ndcg_at_k"] == pytest.approx(expected_ndcg, abs=1e-6)

    def test_hand_calculated_graded_ndcg_exact(self) -> None:
        # grades: d1=1, d2=0, d3=2, d4=2 ; retrieved = [d1, d2, d3] ; k = 3
        # DCG@3 = (2^1 - 1)/log2(2) + 0 + (2^2 - 1)/log2(4) = 1.0 + 1.5 = 2.5
        # Ideal order [2, 2, 1] -> gains [3, 3, 1]
        # IDCG@3 = 3/log2(2) + 3/log2(3) + 1/log2(4)
        retrieved = ["d1", "d2", "d3"]
        grades = {"d1": 1, "d2": 0, "d3": 2, "d4": 2}
        relevant = {"d1", "d3", "d4"}

        m_graded = compute_query_metrics(retrieved, relevant, k=3, grades=grades)
        m_binary = compute_query_metrics(retrieved, relevant, k=3, grades=None)

        dcg = 1.0 / math.log2(2) + 3.0 / math.log2(4)
        idcg = 3.0 / math.log2(2) + 3.0 / math.log2(3) + 1.0 / math.log2(4)
        assert m_graded["ndcg_at_k"] == pytest.approx(dcg / idcg, abs=1e-6)
        assert m_graded["ndcg_at_k"] != pytest.approx(m_binary["ndcg_at_k"], abs=1e-4)

    def test_perfect_ranking_yields_ones(self) -> None:
        m = compute_query_metrics(["a", "b"], {"a", "b"}, k=2, grades={"a": 2, "b": 2})
        assert m == {
            "precision_at_k": pytest.approx(1.0),
            "recall": pytest.approx(1.0),
            "f1": pytest.approx(1.0),
            "average_precision": pytest.approx(1.0),
            "ndcg_at_k": pytest.approx(1.0),
        }

    def test_empty_retrieved_or_relevant_returns_zeros_without_error(self) -> None:
        zeros = {
            "precision_at_k": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "average_precision": 0.0,
            "ndcg_at_k": 0.0,
        }
        assert compute_query_metrics([], {"d1", "d2"}, k=5) == zeros
        assert compute_query_metrics(["d1", "d2"], set(), k=5) == zeros
        assert compute_query_metrics([], set(), k=5, grades={}) == zeros
        assert compute_query_metrics(["d1"], {"d1"}, k=0)["precision_at_k"] == 0.0
        assert compute_query_metrics(["d1"], {"d1"}, k=0)["ndcg_at_k"] == 0.0

    def test_duplicate_retrieved_ids_do_not_inflate_metrics(self) -> None:
        m = compute_query_metrics(["d1", "d1", "d2"], {"d1", "d3"}, k=2)
        assert m["precision_at_k"] == pytest.approx(0.5)
        assert m["recall"] == pytest.approx(0.5)


class TestEvaluateModels:
    def test_evaluate_models_on_toy_fixture_with_bilingual_and_boolean_queries(
        self, tmp_path: Path, toy_index, toy_docs
    ) -> None:
        docs_by_id = {d.doc_id: d for d in toy_docs}
        queries_file = tmp_path / "queries.json"
        qrels_file = tmp_path / "qrels.csv"

        queries_payload = [
            {"query_id": "q1", "text": "تجنيد", "category": "formal_ar", "boolean": False},
            {"query_id": "q2", "text": "بطاقة", "category": "formal_ar", "boolean": False},
            {"query_id": "q3", "text": "تجنيد OR بطاقة", "category": "boolean", "boolean": True},
            {"query_id": "q4", "text": "nonexistent_term_xyz", "category": "english", "boolean": False},
        ]
        queries_file.write_text(
            json.dumps(queries_payload, ensure_ascii=False), encoding="utf-8"
        )
        qrels_file.write_text(
            "query_id,doc_id,relevance\n"
            "q1,proc_military_postpone,2\n"
            "q2,proc_national_id,2\n"
            "q2,proc_criminal_record,1\n"
            "q3,proc_military_postpone,2\n"
            "q3,proc_national_id,1\n"
            "q4,proc_birth_cert,2\n",
            encoding="utf-8",
        )

        report = evaluate_models(queries_file, qrels_file, toy_index, docs_by_id, k=3)
        assert isinstance(report, EvaluationReport)
        assert report.k == 3
        assert set(report.per_query.keys()) == {"boolean", "tfidf", "bm25"}
        assert set(report.summary.keys()) == {"boolean", "tfidf", "bm25"}
        assert set(report.pr_curves.keys()) == {"boolean", "tfidf", "bm25"}

        # All three models produce 11-point PR curves
        for model in ("boolean", "tfidf", "bm25"):
            assert len(report.pr_curves[model]) == 11
            assert set(report.summary[model].keys()) == {"P@K", "Recall", "F1", "MAP", "NDCG@K"}
            for metric_val in report.summary[model].values():
                assert 0.0 <= metric_val <= 1.0

        # Boolean order is ascending doc_id (D11)
        bool_q3 = report.retrieved["boolean"]["q3"]
        assert bool_q3 == sorted(bool_q3)

        # Diagnostic fields populated for analyze_failures
        assert report.query_texts["q1"] == "تجنيد"
        assert report.relevant["q2"] == ["proc_criminal_record", "proc_national_id"]

        # Report round-trips cleanly through JSON with Arabic preserved
        restored = EvaluationReport.from_dict(
            json.loads(json.dumps(report.to_dict(), ensure_ascii=False))
        )
        assert restored == report

    def test_evaluate_models_handles_empty_files_and_malformed_boolean(
        self, tmp_path: Path, toy_index, toy_docs
    ) -> None:
        docs_by_id = {d.doc_id: d for d in toy_docs}
        q_empty = tmp_path / "empty_q.json"
        r_empty = tmp_path / "empty_r.csv"
        q_empty.write_text("[]", encoding="utf-8")
        r_empty.write_text("query_id,doc_id,relevance\n", encoding="utf-8")

        empty_report = evaluate_models(q_empty, r_empty, toy_index, docs_by_id, k=5)
        for model in ("boolean", "tfidf", "bm25"):
            assert empty_report.summary[model]["MAP"] == 0.0
            assert len(empty_report.pr_curves[model]) == 11

        # Malformed Boolean syntax should not crash evaluate_models
        q_bad = tmp_path / "bad_q.json"
        q_bad.write_text(
            json.dumps([{"query_id": "qb", "text": "((AND", "category": "boolean", "boolean": True}]),
            encoding="utf-8",
        )
        bad_report = evaluate_models(q_bad, r_empty, toy_index, docs_by_id, k=5)
        assert bad_report.retrieved["boolean"]["qb"] == []


class TestAnalyzeFailures:
    def test_flags_low_precision_and_low_recall_with_missed_docs_and_reasons(self) -> None:
        report = EvaluationReport(
            k=5,
            per_query={
                "bm25": {
                    "q_good": QueryMetrics(k=5, precision_at_k=0.6, recall=0.8, f1=0.68, average_precision=0.75, ndcg_at_k=0.8),
                    "q_zero": QueryMetrics(k=5, precision_at_k=0.0, recall=0.0, f1=0.0, average_precision=0.0, ndcg_at_k=0.0),
                    "q_low_rec": QueryMetrics(k=5, precision_at_k=0.4, recall=0.25, f1=0.307, average_precision=0.25, ndcg_at_k=0.3),
                    "q_low_p": QueryMetrics(k=5, precision_at_k=0.2, recall=1.0, f1=0.333, average_precision=0.5, ndcg_at_k=0.5),
                },
                "boolean": {
                    "q_zero": QueryMetrics(k=5, precision_at_k=0.0, recall=0.0, f1=0.0, average_precision=0.0, ndcg_at_k=0.0),
                },
            },
            query_texts={
                "q_good": "تجديد بطاقة",
                "q_zero": "3ayez fish w tashbeeh",
                "q_low_rec": "استخراج جواز سفر",
                "q_low_p": "شهادة ميلاد",
            },
            retrieved={
                "bm25": {
                    "q_good": ["d1", "d2"],
                    "q_zero": [],
                    "q_low_rec": ["d1", "d9"],
                    "q_low_p": ["d9", "d8", "d7", "d6", "d1", "d2"],
                },
                "boolean": {
                    "q_zero": [],
                },
            },
            relevant={
                "q_good": ["d1", "d2"],
                "q_zero": ["proc_criminal_record"],
                "q_low_rec": ["d1", "d2", "d3", "d4"],
                "q_low_p": ["d1", "d2"],
            },
        )

        failures = analyze_failures(report)
        assert all(isinstance(f, FailureCase) for f in failures)

        # q_good must NOT be flagged (P@5=0.6 >= 0.4 and Recall=0.8 >= 0.5)
        flagged_pairs = {(f.model, f.query_id) for f in failures}
        assert ("bm25", "q_good") not in flagged_pairs
        assert flagged_pairs == {
            ("bm25", "q_zero"),
            ("bm25", "q_low_rec"),
            ("bm25", "q_low_p"),
            ("boolean", "q_zero"),
        }

        by_key = {(f.model, f.query_id): f for f in failures}
        assert by_key[("bm25", "q_zero")].missed_doc_ids == ["proc_criminal_record"]
        assert by_key[("bm25", "q_zero")].query_text == "3ayez fish w tashbeeh"
        assert "Franco" in by_key[("bm25", "q_zero")].reason
        assert by_key[("bm25", "q_low_rec")].missed_doc_ids == ["d2", "d3", "d4"]
        assert by_key[("bm25", "q_low_p")].missed_doc_ids == ["d2"]  # ranked 6th, below top-5
        assert "Boolean" in by_key[("boolean", "q_zero")].reason


def test_evaluator_module_layer_purity() -> None:
    source = Path(evaluator_module.__file__).read_text(encoding="utf-8")
    imports = [
        line.strip()
        for line in source.splitlines()
        if line.lstrip().startswith(("import ", "from "))
    ]
    forbidden = ("PySide6", "pyqtgraph", "ui.", "tests", "core.indexer", "core.ingestion")
    assert not [line for line in imports if any(f in line for f in forbidden)]
    # Verify explicit encoding="utf-8" on any file read calls
    for line in source.splitlines():
        if "read_text(" in line or "open(" in line:
            assert 'encoding="utf-8"' in line