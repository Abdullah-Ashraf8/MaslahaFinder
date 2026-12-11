"""Tests for core/indexer.py (Issue #6).

Structure
---------
* ``gold_index`` is parametrised over the real ``InvertedIndex`` and
  ``tests.fakes.FakeInvertedIndex``; both are built from the same hand-written
  token map and must satisfy the same hand-calculated golden numbers.
* The golden corpus (A, B, C) was worked out by hand -- see the comment block.
* Real-index-only tests cover positions, persistence, tracing, edge cases.
* One integration test compares the real pipeline on the toy fixture with the
  shared ``toy_index`` fixture (the README goldens).
"""

from __future__ import annotations

import dataclasses
import json
import math
import re
import time
from pathlib import Path

import pytest

from core import indexer as ix
from core.indexer import (
    DEFAULT_FIELD_BOOSTS,
    FIELD_ORDER,
    INDEX_FORMAT_VERSION,
    InvertedIndex,
    build_index,
    corpus_fingerprint,
    default_index_cache_path,
    document_field_texts,
    load_index,
    save_index,
    tokenize_document,
    trace_build_index,
)
from core.models import InvertedIndexProtocol
from tests.fakes import FakeInvertedIndex

# --------------------------------------------------------------------------- #
# Hand-calculated golden corpus (D1 boosts: title 3, required_docs 2.5,
# authority 2, steps/fees_and_time/legal_basis 1)
#
#   A: title [x y]            steps [x z x]
#   B: title [y]   required_docs [z z]   authority [x]
#   C: steps [w]
#
#   N = 3          df: x=2 (A,B)  y=2 (A,B)  z=2 (A,B)  w=1 (C)
#   idf = log10(N/df): x,y,z -> log10(3/2)   w -> log10(3)
#
#   raw tf        A: x=3 (title1+steps2) y=1 z=1     B: x=1 y=1 z=2     C: w=1
#   tf_w (D2)     A: x=3*1+1*2=5  y=3*1=3  z=1       B: x=2*1=2 y=3 z=2.5*2=5   C: w=1
#   w = 1+log10(tf_w)
#   len_f         A: title2 steps3 ; B: title1 req2 auth1 ; C: steps1
#   dl_w          A: 3*2+1*3 = 9 ; B: 3*1+2.5*2+2*1 = 10 ; C: 1
#   avg dl_w      (9+10+1)/3 = 20/3
#   field avgs    title 1, required_docs 2/3, authority 1/3, steps 4/3, others 0
#   positions(A)  x:[0,0,2] (title@0, steps@0, steps@2)  y:[1]  z:[1]
# --------------------------------------------------------------------------- #
GOLD_TOKENS = {
    "A": {"title": ["x", "y"], "steps": ["x", "z", "x"]},
    "B": {"title": ["y"], "required_docs": ["z", "z"], "authority": ["x"]},
    "C": {"steps": ["w"]},
}

LOG10_3_OVER_2 = math.log10(1.5)
LOG10_3 = math.log10(3.0)
ABS = 1e-9


def _full(tokens):
    return {
        doc_id: {field: list(fields.get(field, [])) for field in FIELD_ORDER}
        for doc_id, fields in tokens.items()
    }


@pytest.fixture(params=["real", "fake"])
def gold_index(request):
    tokens = _full(GOLD_TOKENS)
    if request.param == "real":
        return InvertedIndex.from_field_tokens(tokens)
    return FakeInvertedIndex.from_tokens(tokens)


@pytest.fixture
def real_gold():
    return InvertedIndex.from_field_tokens(_full(GOLD_TOKENS))


def _as_list(value):
    return list(value.values()) if isinstance(value, dict) else list(value)


def _as_dict(value):
    return dict(value) if isinstance(value, dict) else {i.doc_id: i for i in value}


# --------------------------------------------------------------------------- #
# Golden tests -- must pass for BOTH real and fake
# --------------------------------------------------------------------------- #
class TestGoldenBothImplementations:
    def test_conforms_to_protocol(self, gold_index):
        assert isinstance(gold_index, InvertedIndexProtocol)

    def test_doc_ids_vocabulary_and_N(self, gold_index):
        assert gold_index.all_doc_ids() == ["A", "B", "C"]
        assert gold_index.vocabulary() == {"x", "y", "z", "w"}
        assert gold_index.stats.num_docs == 3

    def test_df(self, gold_index):
        assert [gold_index.df(t) for t in ("x", "y", "z", "w")] == [2, 2, 2, 1]
        assert gold_index.df("missing") == 0

    def test_idf_is_log10_N_over_df(self, gold_index):
        for term in ("x", "y", "z"):
            assert gold_index.idf(term) == pytest.approx(LOG10_3_OVER_2, abs=ABS)
        assert gold_index.idf("w") == pytest.approx(LOG10_3, abs=ABS)
        assert gold_index.idf("missing") == 0.0

    def test_postings_sorted_ascending_by_doc_id(self, gold_index):
        for term in gold_index.vocabulary():
            ids = [p.doc_id for p in gold_index.postings(term)]
            assert ids == sorted(ids)
        assert [p.doc_id for p in gold_index.postings("x")] == ["A", "B"]
        assert gold_index.postings("missing") == []

    def test_raw_tf_and_field_tfs(self, gold_index):
        by_doc = {p.doc_id: p for p in gold_index.postings("x")}
        assert by_doc["A"].tf == 3
        assert {k: v for k, v in by_doc["A"].field_tfs.items() if v} == {"title": 1, "steps": 2}
        assert by_doc["B"].tf == 1
        assert {k: v for k, v in by_doc["B"].field_tfs.items() if v} == {"authority": 1}

    def test_invariant_tf_equals_sum_field_tfs_equals_len_positions(self, gold_index):
        for term in gold_index.vocabulary():
            for posting in gold_index.postings(term):
                assert posting.tf == sum(posting.field_tfs.values()) == len(posting.positions)

    def test_weighted_tf_boost_inside_the_log_input(self, gold_index):
        expected = {
            ("x", "A"): 5.0, ("y", "A"): 3.0, ("z", "A"): 1.0,
            ("x", "B"): 2.0, ("y", "B"): 3.0, ("z", "B"): 5.0,
            ("w", "C"): 1.0,
        }
        for (term, doc), value in expected.items():
            assert gold_index.weighted_tf(term, doc) == pytest.approx(value, abs=ABS)
        assert gold_index.weighted_tf("x", "C") == 0.0
        assert gold_index.weighted_tf("missing", "A") == 0.0

    def test_weighted_doc_length_and_average(self, gold_index):
        assert gold_index.doc_length("A") == pytest.approx(9.0, abs=ABS)
        assert gold_index.doc_length("B") == pytest.approx(10.0, abs=ABS)
        assert gold_index.doc_length("C") == pytest.approx(1.0, abs=ABS)
        assert gold_index.stats.avg_doc_length == pytest.approx(20.0 / 3.0, abs=ABS)

    def test_doc_vector_without_idf(self, gold_index):
        vec = gold_index.doc_vector("A", with_idf=False)
        assert vec["x"] == pytest.approx(1 + math.log10(5), abs=ABS)
        assert vec["y"] == pytest.approx(1 + math.log10(3), abs=ABS)
        assert vec["z"] == pytest.approx(1.0, abs=ABS)
        assert gold_index.doc_vector("A") == vec  # default is with_idf=False

    def test_doc_vector_with_idf(self, gold_index):
        vec = gold_index.doc_vector("B", with_idf=True)
        assert vec["y"] == pytest.approx((1 + math.log10(3)) * LOG10_3_OVER_2, abs=ABS)
        assert vec["z"] == pytest.approx((1 + math.log10(5)) * LOG10_3_OVER_2, abs=ABS)
        assert vec["x"] == pytest.approx((1 + math.log10(2)) * LOG10_3_OVER_2, abs=ABS)
        only_c = gold_index.doc_vector("C", with_idf=True)
        assert only_c == {"w": pytest.approx(1.0 * LOG10_3, abs=ABS)}

    def test_doc_norm_is_l2_of_no_idf_vector(self, gold_index):
        a = math.sqrt((1 + math.log10(5)) ** 2 + (1 + math.log10(3)) ** 2 + 1.0)
        b = math.sqrt((1 + math.log10(3)) ** 2 + (1 + math.log10(5)) ** 2 + (1 + math.log10(2)) ** 2)
        assert gold_index.doc_norm("A") == pytest.approx(a, abs=ABS)
        assert gold_index.doc_norm("B") == pytest.approx(b, abs=ABS)
        assert gold_index.doc_norm("C") == pytest.approx(1.0, abs=ABS)

    def test_unknown_doc_never_raises(self, gold_index):
        assert gold_index.doc_length("nope") == 0.0
        assert gold_index.doc_norm("nope") == 0.0
        assert gold_index.doc_vector("nope") == {}
        assert gold_index.doc_vector("nope", with_idf=True) == {}


# --------------------------------------------------------------------------- #
# Real-index details
# --------------------------------------------------------------------------- #
class TestRealIndexDetails:
    def test_stats_tables_and_field_averages(self, real_gold):
        stats = real_gold.stats
        assert stats.vocab_size == 4
        assert stats.df_table == {"w": 1, "x": 2, "y": 2, "z": 2}
        assert stats.idf_table["w"] == pytest.approx(LOG10_3, abs=ABS)
        assert stats.idf_table["x"] == pytest.approx(LOG10_3_OVER_2, abs=ABS)
        expected = {
            "title": 1.0, "required_docs": 2 / 3, "authority": 1 / 3,
            "steps": 4 / 3, "fees_and_time": 0.0, "legal_basis": 0.0,
        }
        assert set(stats.field_avg_lengths) == set(FIELD_ORDER)
        for field, value in expected.items():
            assert stats.field_avg_lengths[field] == pytest.approx(value, abs=ABS)

    def test_positions_are_zero_based_field_indices(self, real_gold):
        by_term = {t: {p.doc_id: p for p in real_gold.postings(t)} for t in real_gold.vocabulary()}
        assert by_term["x"]["A"].positions == [0, 0, 2]  # title@0, steps@0, steps@2
        assert by_term["y"]["A"].positions == [1]
        assert by_term["z"]["A"].positions == [1]
        assert by_term["z"]["B"].positions == [0, 1]
        assert by_term["w"]["C"].positions == [0]

    def test_default_boosts_are_d1(self):
        assert DEFAULT_FIELD_BOOSTS == {
            "title": 3.0, "required_docs": 2.5, "authority": 2.0,
            "steps": 1.0, "fees_and_time": 1.0, "legal_basis": 1.0,
        }
        assert "synonyms" not in DEFAULT_FIELD_BOOSTS
        assert InvertedIndex.from_field_tokens(_full(GOLD_TOKENS)).field_boosts == DEFAULT_FIELD_BOOSTS

    def test_custom_boosts_change_weighted_values_not_raw_counts(self):
        flat = {f: 1.0 for f in FIELD_ORDER}
        index = InvertedIndex.from_field_tokens(_full(GOLD_TOKENS), field_boosts=flat)
        assert index.weighted_tf("x", "A") == pytest.approx(3.0, abs=ABS)  # raw tf
        assert index.doc_length("B") == pytest.approx(4.0, abs=ABS)
        assert index.postings("x")[0].tf == 3

    def test_returned_containers_are_copies(self, real_gold):
        vec = real_gold.doc_vector("A")
        vec["x"] = 99.0
        assert real_gold.doc_vector("A")["x"] != 99.0
        real_gold.postings("x").clear()
        assert real_gold.df("x") == 2
        real_gold.vocabulary().clear()
        assert real_gold.vocabulary()
        real_gold.all_doc_ids().clear()
        assert real_gold.all_doc_ids() == ["A", "B", "C"]

    def test_field_length_accessor(self, real_gold):
        assert real_gold.field_length("A", "steps") == 3
        assert real_gold.field_length("B", "required_docs") == 2
        assert real_gold.field_length("nope", "steps") == 0

    def test_empty_string_tokens_are_ignored(self):
        index = InvertedIndex.from_field_tokens({"A": {"title": ["a", "", "b"]}})
        assert index.field_length("A", "title") == 2
        assert [p.positions for p in index.postings("b")] == [[1]]


# --------------------------------------------------------------------------- #
# Edge cases / guards
# --------------------------------------------------------------------------- #
class TestEdgeCases:
    def test_empty_corpus_is_a_valid_index(self):
        index = build_index([], {})
        assert index.stats.num_docs == 0
        assert index.stats.vocab_size == 0
        assert index.stats.avg_doc_length == 0.0
        assert index.all_doc_ids() == [] and index.vocabulary() == set()
        assert index.idf("x") == 0.0 and index.df("x") == 0
        assert index.postings("x") == [] and index.doc_vector("D") == {}

    def test_none_inputs_are_tolerated(self):
        index = build_index(None, None)  # type: ignore[arg-type]
        assert index.stats.num_docs == 0

    def test_df_equals_N_gives_zero_idf_not_nan(self):
        index = InvertedIndex.from_field_tokens(
            {"A": {"title": ["t"]}, "B": {"title": ["t", "u"]}}
        )
        assert index.idf("t") == 0.0
        assert index.idf("u") == pytest.approx(math.log10(2), abs=ABS)
        assert index.doc_vector("A", with_idf=True) == {"t": 0.0}
        assert all(math.isfinite(index.idf(t)) for t in index.vocabulary())

    def test_document_with_no_tokens(self):
        index = InvertedIndex.from_field_tokens({"E": {}, "A": {"title": ["a"]}})
        assert index.all_doc_ids() == ["A", "E"]
        assert index.doc_length("E") == 0.0
        assert index.doc_norm("E") == 0.0
        assert index.doc_vector("E") == {}
        assert index.stats.avg_doc_length == pytest.approx(1.5, abs=ABS)  # (3 + 0) / 2

    def test_zero_boost_field_does_not_break_vectors(self):
        boosts = {**DEFAULT_FIELD_BOOSTS, "title": 0.0}
        index = InvertedIndex.from_field_tokens({"A": {"title": ["a"]}}, field_boosts=boosts)
        assert index.weighted_tf("a", "A") == 0.0
        assert index.doc_vector("A") == {} and index.doc_norm("A") == 0.0

    def test_extra_unknown_field_is_kept(self):
        index = InvertedIndex.from_field_tokens({"A": {"title": ["a"], "notes": ["a", "b"]}})
        assert index.stats.field_avg_lengths["notes"] == 2.0
        assert index.field_length("A", "notes") == 2
        assert index.weighted_tf("a", "A") == pytest.approx(3.0 + 1.0, abs=ABS)  # unknown boost -> 1.0

    def test_invalid_postings_are_rejected(self):
        from core.models import Posting

        bad = Posting(doc_id="A", tf=2, field_tfs={"title": 1}, positions=[0])
        with pytest.raises(ValueError, match="invariant"):
            InvertedIndex(postings={"t": [bad]}, field_lengths={"A": {"title": 1}})
        ok = Posting(doc_id="A", tf=1, field_tfs={"title": 1}, positions=[0])
        with pytest.raises(ValueError, match="Duplicate posting"):
            InvertedIndex(postings={"t": [ok, ok]}, field_lengths={"A": {"title": 1}})


# --------------------------------------------------------------------------- #
# build_index: field assembly + D9 call contract (tokeniser patched)
# --------------------------------------------------------------------------- #
@pytest.fixture
def whitespace_tokenizer(monkeypatch):
    calls = []

    def fake(text, **kwargs):
        calls.append((text, kwargs))
        return [(w, 1.0) for w in text.split()]

    monkeypatch.setattr(ix, "preprocess_text", fake)
    return calls


@pytest.fixture
def assembled(toy_docs, toy_taxonomy):
    docs, taxonomy = _as_list(toy_docs), _as_dict(toy_taxonomy)
    item_id = next(iter(taxonomy))
    taxonomy[item_id] = dataclasses.replace(taxonomy[item_id], name_ar="nameA", name_en="nameB")
    doc = dataclasses.replace(
        docs[0],
        doc_id="ASM",
        title_ar="alpha",
        title_en="beta",
        authority="gamma delta",
        steps=["alpha step"],
        fees_and_time="fee",
        legal_basis="law",
        required_doc_ids=[item_id, "NOT-IN-TAXONOMY"],
    )
    return doc, taxonomy


class TestBuildIndex:
    def test_field_texts(self, assembled):
        doc, taxonomy = assembled
        texts = document_field_texts(doc, taxonomy)
        assert texts == {
            "title": "alpha beta",
            "required_docs": "nameA nameB",
            "authority": "gamma delta",
            "steps": "alpha step",
            "fees_and_time": "fee",
            "legal_basis": "law",
        }

    def test_calls_preprocess_with_index_time_flags(self, assembled, whitespace_tokenizer):
        doc, taxonomy = assembled
        build_index([doc], taxonomy, use_stemmer=False)
        assert whitespace_tokenizer, "preprocess_text was never called"
        for _text, kwargs in whitespace_tokenizer:
            assert kwargs == {"use_stemmer": False, "expand_synonyms": False, "is_query": False}
        tokenize_document(doc, taxonomy, use_stemmer=True)
        assert whitespace_tokenizer[-1][1]["use_stemmer"] is True

    def test_weighted_length_and_tf_from_real_assembly(self, assembled, whitespace_tokenizer):
        doc, taxonomy = assembled
        index = build_index([doc], taxonomy)
        # 3*2 + 2.5*2 + 2*2 + 1*2 + 1*1 + 1*1 = 19
        assert index.doc_length("ASM") == pytest.approx(19.0, abs=ABS)
        assert index.stats.avg_doc_length == pytest.approx(19.0, abs=ABS)
        assert index.weighted_tf("alpha", "ASM") == pytest.approx(3.0 + 1.0, abs=ABS)
        assert index.use_stemmer is True
        assert index.df("nameA") == 1  # canonical document names are searchable

    def test_blank_fields_are_skipped_without_calling_the_tokenizer(self, assembled, whitespace_tokenizer):
        doc, taxonomy = assembled
        blank = dataclasses.replace(doc, authority="", fees_and_time="", legal_basis="", steps=[])
        tokens = tokenize_document(blank, taxonomy)
        assert tokens["authority"] == tokens["steps"] == tokens["legal_basis"] == []
        assert len(whitespace_tokenizer) == 2  # title + required_docs only

    def test_duplicate_doc_ids_rejected(self, assembled, whitespace_tokenizer):
        doc, taxonomy = assembled
        with pytest.raises(ValueError, match="Duplicate doc_id"):
            build_index([doc, doc], taxonomy)
        with pytest.raises(ValueError, match="Duplicate doc_id"):
            list(trace_build_index([doc, doc], taxonomy))

    def test_build_is_deterministic_regardless_of_doc_order(self, toy_docs, toy_taxonomy):
        docs, taxonomy = _as_list(toy_docs), _as_dict(toy_taxonomy)
        a = build_index(docs, taxonomy)
        b = build_index(list(reversed(docs)), taxonomy)
        assert a.to_payload() == b.to_payload()


# --------------------------------------------------------------------------- #
# Real pipeline on the toy fixture vs. the shared (README-golden) fixture index
# --------------------------------------------------------------------------- #
def _assert_equivalent(real, other):
    assert real.all_doc_ids() == other.all_doc_ids()
    assert real.vocabulary() == other.vocabulary()
    assert real.stats.num_docs == other.stats.num_docs
    assert real.stats.avg_doc_length == pytest.approx(other.stats.avg_doc_length, abs=ABS)
    for term in real.vocabulary():
        assert real.df(term) == other.df(term), term
        assert real.idf(term) == pytest.approx(other.idf(term), abs=ABS), term
        real_p, other_p = real.postings(term), other.postings(term)
        assert [p.doc_id for p in real_p] == [p.doc_id for p in other_p]
        for rp, op in zip(real_p, other_p):
            assert rp.tf == op.tf
            assert {k: v for k, v in rp.field_tfs.items() if v} == {
                k: v for k, v in op.field_tfs.items() if v
            }
        for doc_id in real.all_doc_ids():
            assert real.weighted_tf(term, doc_id) == pytest.approx(
                other.weighted_tf(term, doc_id), abs=ABS
            )
    for doc_id in real.all_doc_ids():
        assert real.doc_length(doc_id) == pytest.approx(other.doc_length(doc_id), abs=ABS)
        assert real.doc_norm(doc_id) == pytest.approx(other.doc_norm(doc_id), abs=ABS)
        for with_idf in (False, True):
            r, o = real.doc_vector(doc_id, with_idf=with_idf), other.doc_vector(doc_id, with_idf=with_idf)
            for term in set(r) | set(o):
                assert r.get(term, 0.0) == pytest.approx(o.get(term, 0.0), abs=ABS), (doc_id, term)


class TestAgainstIndependentFake:
    @pytest.mark.parametrize("use_stemmer", [True, False])
    def test_real_index_matches_fake_built_from_the_same_tokens(self, toy_docs, toy_taxonomy, use_stemmer):
        docs, taxonomy = _as_list(toy_docs), _as_dict(toy_taxonomy)
        real = build_index(docs, taxonomy, use_stemmer=use_stemmer)
        tokens = {d.doc_id: tokenize_document(d, taxonomy, use_stemmer) for d in docs}
        fake = FakeInvertedIndex.from_tokens(tokens, use_stemmer=use_stemmer)
        _assert_equivalent(real, fake)

    def test_toy_corpus_matches_shared_fixture_goldens(self, toy_docs, toy_taxonomy, toy_index):
        """Verify both README raw-token goldens (48.2) and real taxonomy-expanded pipeline (70.2).

        ``conftest.toy_index`` uses raw whitespace splits and raw ``required_doc_ids``
        (README §1, ``avg_doc_length = 48.2``), whereas ``build_index`` expands
        ``required_doc_ids`` into canonical AR+EN taxonomy names and runs D9
        preprocessing + stemming (``avg_doc_length = 70.2``).
        """
        docs, taxonomy = _as_list(toy_docs), _as_dict(toy_taxonomy)

        # 1. Under README §1 raw tokenization, InvertedIndex reproduces toy_index (48.2) exactly.
        raw_readme_tokens = {
            doc.doc_id: {
                "title": doc.title_ar.split() + [w.lower() for w in doc.title_en.split()],
                "required_docs": list(doc.required_doc_ids),
                "authority": doc.authority.split(),
                "steps": " ".join(doc.steps).split(),
                "fees_and_time": doc.fees_and_time.split(),
                "legal_basis": doc.legal_basis.split(),
            }
            for doc in docs
        }
        readme_real = InvertedIndex.from_field_tokens(raw_readme_tokens)
        _assert_equivalent(readme_real, toy_index)
        assert readme_real.stats.avg_doc_length == pytest.approx(48.2, abs=ABS)

        # 2. Full build_index pipeline (taxonomy name expansion + D9 preprocessing) yields 70.2.
        real = build_index(docs, taxonomy)
        assert real.stats.num_docs == toy_index.stats.num_docs == 5
        assert real.stats.avg_doc_length == pytest.approx(70.2, abs=ABS)

    def test_toy_invariants_and_sorting_hold_on_real_pipeline(self, toy_docs, toy_taxonomy):
        index = build_index(_as_list(toy_docs), _as_dict(toy_taxonomy))
        assert index.vocabulary()
        for term in index.vocabulary():
            ids = [p.doc_id for p in index.postings(term)]
            assert ids == sorted(ids) and len(ids) == len(set(ids))
            for p in index.postings(term):
                assert p.tf == sum(p.field_tfs.values()) == len(p.positions)


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #
ARABIC_TOKENS = {
    "D1": {"title": ["تجنيد", "بطاقه", "تجنيد"], "steps": ["تجنيد", "passport", "7ala"]},
    "D2": {"title": ["جواز", "سفر"], "required_docs": ["بطاقه", "صوره"], "legal_basis": ["قانون"]},
    "D3": {},
}


def _snapshot(index):
    return {
        "payload": index.to_payload(),
        "stats": dataclasses.asdict(index.stats),
        "norms": {d: index.doc_norm(d) for d in index.all_doc_ids()},
        "lengths": {d: index.doc_length(d) for d in index.all_doc_ids()},
        "vectors": {d: index.doc_vector(d, with_idf=True) for d in index.all_doc_ids()},
        "use_stemmer": index.use_stemmer,
        "boosts": index.field_boosts,
    }


class TestPersistence:
    def test_round_trip_has_zero_loss(self, tmp_path):
        original = InvertedIndex.from_field_tokens(_full(ARABIC_TOKENS), use_stemmer=False)
        path = tmp_path / "nested" / "index_cache.json"
        save_index(original, path)
        loaded = load_index(path)
        assert _snapshot(loaded) == _snapshot(original)
        # explicit checks on the three things the issue names: Arabic, field_tfs, positions
        for term in original.vocabulary():
            assert loaded.postings(term) == original.postings(term)
        assert loaded.postings("تجنيد")[0].field_tfs == {"title": 2, "steps": 1}
        assert loaded.postings("تجنيد")[0].positions == [0, 2, 0]
        assert loaded.use_stemmer is False
        assert isinstance(loaded, InvertedIndexProtocol)

    def test_round_trip_through_real_pipeline(self, toy_docs, toy_taxonomy, tmp_path):
        original = build_index(_as_list(toy_docs), _as_dict(toy_taxonomy))
        path = tmp_path / "c.json"
        save_index(original, path)
        loaded = load_index(path)
        assert _snapshot(loaded) == _snapshot(original)
        assert loaded.fingerprint == original.fingerprint != ""

    def test_file_is_utf8_json_without_ascii_escapes_or_bom(self, tmp_path):
        path = tmp_path / "c.json"
        save_index(InvertedIndex.from_field_tokens(_full(ARABIC_TOKENS)), path)
        raw = path.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf")
        text = raw.decode("utf-8")
        assert "تجنيد" in text and "بطاقه" in text
        assert not re.search(r"\\u[0-9a-fA-F]{4}", text)  # ensure_ascii=False
        assert json.loads(text)["format_version"] == INDEX_FORMAT_VERSION

    def test_save_is_atomic_overwrites_and_leaves_no_temp_file(self, tmp_path):
        path = tmp_path / "c.json"
        save_index(InvertedIndex.from_field_tokens(_full(GOLD_TOKENS)), path)
        save_index(InvertedIndex.from_field_tokens(_full(ARABIC_TOKENS)), path)
        assert load_index(path).df("تجنيد") == 1
        assert list(tmp_path.glob("*.tmp")) == []

    def test_cache_path_is_under_user_data_dir(self, tmp_path, monkeypatch):
        from core.paths import get_user_data_dir

        monkeypatch.setenv("MASLAHAFINDER_USER_DATA_DIR", str(tmp_path))
        cache = default_index_cache_path()
        assert cache.name == "index_cache.json"
        assert cache.parent.resolve() == get_user_data_dir().resolve() == tmp_path.resolve()
        save_index(InvertedIndex.from_field_tokens(_full(GOLD_TOKENS)), cache)
        assert load_index(cache).df("x") == 2

    def test_missing_file_raises_file_not_found(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_index(tmp_path / "absent.json")

    @pytest.mark.parametrize(
        "text",
        ["{not json", "[]", "null", '{"format_version": 999}', "{}", ""],
    )
    def test_malformed_or_foreign_files_raise_value_error(self, tmp_path, text):
        path = tmp_path / "bad.json"
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError):
            load_index(path)

    def test_non_utf8_bytes_raise_value_error(self, tmp_path):
        path = tmp_path / "bad.json"
        path.write_bytes(b"\xff\xfe\x00bad")
        with pytest.raises(ValueError):
            load_index(path)

    @pytest.mark.parametrize(
        "mutate",
        [
            lambda p: p.pop("postings"),
            lambda p: p.pop("use_stemmer"),
            lambda p: p["postings"]["x"].__setitem__(0, ["A", 99, {"title": 1}, [0]]),   # D9 broken
            lambda p: p["postings"]["x"].__setitem__(0, ["GHOST", 1, {"title": 1}, [0]]),  # unknown doc
            lambda p: p["postings"]["x"].__setitem__(0, ["A"]),                           # short row
            lambda p: p["doc_ids"].append("EXTRA"),                                       # ids disagree
            lambda p: p.__setitem__("field_lengths", ["not", "a", "dict"]),
        ],
    )
    def test_corrupt_payloads_raise_value_error(self, tmp_path, mutate):
        path = tmp_path / "c.json"
        save_index(InvertedIndex.from_field_tokens(_full(GOLD_TOKENS)), path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        mutate(payload)
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        with pytest.raises(ValueError):
            load_index(path)

    def test_load_is_fast_for_a_realistic_size(self, tmp_path):
        tokens = {
            f"P{i:03d}": {
                "title": [f"t{(i * 7 + j) % 900}" for j in range(6)],
                "steps": [f"w{(i * 13 + j) % 2500}" for j in range(220)],
                "legal_basis": [f"l{(i + j) % 300}" for j in range(40)],
            }
            for i in range(60)
        }
        path = tmp_path / "c.json"
        save_index(InvertedIndex.from_field_tokens(tokens), path)
        start = time.perf_counter()
        loaded = load_index(path)
        elapsed = time.perf_counter() - start
        assert loaded.stats.num_docs == 60
        assert elapsed < 1.0, f"load took {elapsed:.3f}s (D14 target < 1 s)"


# --------------------------------------------------------------------------- #
# Fingerprint
# --------------------------------------------------------------------------- #
class TestFingerprint:
    def test_stable_and_order_independent(self, toy_docs, toy_taxonomy):
        docs, taxonomy = _as_list(toy_docs), _as_dict(toy_taxonomy)
        first = corpus_fingerprint(docs, taxonomy)
        assert first == corpus_fingerprint(list(reversed(docs)), taxonomy)
        assert re.fullmatch(r"[0-9a-f]{64}", first)

    def test_changes_when_content_or_stemmer_changes(self, toy_docs, toy_taxonomy):
        docs, taxonomy = _as_list(toy_docs), _as_dict(toy_taxonomy)
        base = corpus_fingerprint(docs, taxonomy)
        edited = [dataclasses.replace(docs[0], title_en=docs[0].title_en + " x")] + docs[1:]
        assert corpus_fingerprint(edited, taxonomy) != base
        assert corpus_fingerprint(docs, taxonomy, use_stemmer=False) != base
        assert corpus_fingerprint(docs[:-1], taxonomy) != base
        assert corpus_fingerprint([], {}) != base

    def test_tokens_only_index_has_empty_fingerprint(self):
        assert InvertedIndex.from_field_tokens(_full(GOLD_TOKENS)).fingerprint == ""


# --------------------------------------------------------------------------- #
# trace_build_index (D3 two-function pattern)
# --------------------------------------------------------------------------- #
class TestTrace:
    def test_step_indices_start_at_zero_and_increment_by_one(self, toy_docs, toy_taxonomy):
        steps = list(trace_build_index(_as_list(toy_docs), _as_dict(toy_taxonomy)))
        assert [s.step_index for s in steps] == list(range(len(steps)))
        assert steps[0].stage == "start" and steps[-1].stage == "done"

    def test_stages_and_payloads_are_json_serialisable(self, toy_docs, toy_taxonomy):
        docs = _as_list(toy_docs)
        steps = list(trace_build_index(docs, _as_dict(toy_taxonomy)))
        stages = [s.stage for s in steps]
        assert stages.count("tokenize_document") == len(docs)
        for stage in ("build_postings", "collection_statistics", "idf_table", "document_vectors"):
            assert stage in stages
        for s in steps:
            assert s.description
            json.dumps(s.payload, ensure_ascii=False)

    def test_final_summary_matches_build_index(self, toy_docs, toy_taxonomy):
        docs, taxonomy = _as_list(toy_docs), _as_dict(toy_taxonomy)
        index = build_index(docs, taxonomy)
        done = list(trace_build_index(docs, taxonomy))[-1].payload
        assert done["num_docs"] == index.stats.num_docs
        assert done["vocab_size"] == index.stats.vocab_size
        assert done["avg_doc_length"] == pytest.approx(index.stats.avg_doc_length, abs=ABS)
        assert done["fingerprint"] == index.fingerprint

    def test_trace_on_empty_corpus(self):
        steps = list(trace_build_index([], {}))
        assert [s.step_index for s in steps] == list(range(len(steps)))
        assert steps[-1].payload["num_docs"] == 0

    def test_trace_has_same_parameters_as_build(self):
        import inspect

        assert list(inspect.signature(trace_build_index).parameters) == list(
            inspect.signature(build_index).parameters
        )

    def test_tokenize_step_reports_weighted_length(self, assembled, whitespace_tokenizer):
        doc, taxonomy = assembled
        step = next(s for s in trace_build_index([doc], taxonomy) if s.stage == "tokenize_document")
        assert step.payload["doc_id"] == "ASM"
        assert step.payload["weighted_length"] == pytest.approx(19.0, abs=ABS)


# --------------------------------------------------------------------------- #
# Layer purity / encoding rules (CI parity)
# --------------------------------------------------------------------------- #
def test_module_layer_purity_and_utf8_rules():
    source = Path(ix.__file__).read_text(encoding="utf-8")
    imports = [
        line.strip() for line in source.splitlines() if line.lstrip().startswith(("import ", "from "))
    ]
    forbidden = ("PySide6", "pyqtgraph", "retrieval", "ui.", "tests")
    assert not [line for line in imports if any(f in line for f in forbidden)]
    for line in source.splitlines():
        if ".read_text(" in line or ".write_text(" in line:
            assert 'encoding="utf-8"' in line, line
    assert "open(" not in source
    assert "ensure_ascii=False" in source