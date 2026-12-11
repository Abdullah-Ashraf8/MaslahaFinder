"""Tests for core/autocomplete.py (PrefixTrie, build_trie, bounded Levenshtein).

Uses the shared fixtures from tests/conftest.py (``toy_docs``, ``toy_taxonomy``,
``toy_index``); nothing here recomputes IR math.  Franco transliteration is
owned by core.preprocessing, so the Franco-variant mechanism is tested with a
deterministic monkeypatched transliterator (no dependence on franco_map.json).
"""

from __future__ import annotations

import dataclasses
import time
from pathlib import Path

import pytest

from core import autocomplete as ac
from core.autocomplete import (
    MIN_CORRECTABLE_LENGTH,
    RANK_ALIAS,
    RANK_TITLE,
    RANK_VOCAB,
    PrefixTrie,
    bounded_levenshtein,
    build_correction_vocabulary,
    build_trie,
    did_you_mean,
    normalize_key,
    suggest_correction,
)

BIG = 10_000  # "no limit" for membership assertions


def _as_list(value):
    return list(value.values()) if isinstance(value, dict) else list(value)


def _as_dict(value):
    if isinstance(value, dict):
        return dict(value)
    return {item.doc_id: item for item in value}


# --------------------------------------------------------------------------- #
# normalize_key
# --------------------------------------------------------------------------- #
class TestNormalizeKey:
    def test_arabic_hamza_diacritics_and_case(self):
        assert normalize_key("تَأْجِيل") == normalize_key("تاجيل") == "تاجيل"
        assert normalize_key("  PassPort  ") == "passport"

    def test_whitespace_collapsed(self):
        assert normalize_key("a \t  b\n c") == "a b c"

    @pytest.mark.parametrize("bad", [None, 5, "", "   ", b"abc"])
    def test_unusable_input_gives_empty(self, bad):
        assert normalize_key(bad) == ""


# --------------------------------------------------------------------------- #
# Levenshtein boundary tests: distances 0, 1, 2, > 2
# --------------------------------------------------------------------------- #
class TestBoundedLevenshtein:
    @pytest.mark.parametrize(
        ("a", "b", "expected"),
        [
            ("passport", "passport", 0),   # distance 0
            ("تاجيل", "تاجيل", 0),
            ("pasport", "passport", 1),    # distance 1 (insertion)
            ("passpart", "passport", 1),   # distance 1 (substitution)
            ("passportt", "passport", 1),  # distance 1 (deletion)
            ("pasprt", "passport", 2),     # distance 2
            ("تاجل", "تاجيلل", 2),
        ],
    )
    def test_exact_within_bound(self, a, b, expected):
        assert bounded_levenshtein(a, b, 2) == expected
        assert bounded_levenshtein(b, a, 2) == expected  # symmetric

    @pytest.mark.parametrize(
        ("a", "b"),
        [
            ("kitten", "sitting"),   # true distance 3, similar lengths
            ("pasrt", "passport"),   # length gap 3 > bound (prefilter path)
            ("abc", "xyz"),
        ],
    )
    def test_over_bound_returns_bound_plus_one(self, a, b):
        assert bounded_levenshtein(a, b, 2) == 3
        assert bounded_levenshtein(a, b, 2) > 2

    def test_true_distance_when_bound_is_large(self):
        assert bounded_levenshtein("kitten", "sitting", 10) == 3

    def test_empty_strings(self):
        assert bounded_levenshtein("", "", 2) == 0
        assert bounded_levenshtein("", "ab", 2) == 2
        assert bounded_levenshtein("ab", "", 2) == 2
        assert bounded_levenshtein("", "abc", 2) == 3

    def test_zero_and_negative_bound(self):
        assert bounded_levenshtein("a", "a", 0) == 0
        assert bounded_levenshtein("a", "b", 0) == 1
        assert bounded_levenshtein("a", "b", -5) == 1


# --------------------------------------------------------------------------- #
# suggest_correction / did_you_mean
# --------------------------------------------------------------------------- #
VOCAB = {"تاجيل", "تجنيد", "جواز", "passport", "permit", "military", "fish"}


class TestSuggestCorrection:
    def test_issue_examples(self):
        assert suggest_correction("pasport", VOCAB) == "passport"
        assert suggest_correction("تاجل", VOCAB) == "تاجيل"  # missing ya
        assert suggest_correction("تاجيل", VOCAB) == "تاجيل"  # exact (distance 0)

    def test_input_is_normalised_before_matching(self):
        assert suggest_correction("تأجيل", VOCAB) == "تاجيل"  # hamza form
        assert suggest_correction("PASPORT", VOCAB) == "passport"

    def test_boundary_distances(self):
        assert suggest_correction("passport", VOCAB) == "passport"         # 0
        assert suggest_correction("pasport", VOCAB) == "passport"          # 1
        assert suggest_correction("pasprt", VOCAB) == "passport"           # 2
        assert suggest_correction("pasrt", VOCAB) is None                  # > 2

    def test_max_distance_parameter(self):
        assert suggest_correction("pasprt", VOCAB, max_distance=1) is None
        assert suggest_correction("pasprt", VOCAB, max_distance=2) == "passport"
        assert suggest_correction("pasport", VOCAB, max_distance=0) is None
        assert suggest_correction("passport", VOCAB, max_distance=0) == "passport"
        assert suggest_correction("pasport", VOCAB, max_distance=-3) is None

    @pytest.mark.parametrize("bad", ["", "   ", None, 7])
    def test_empty_or_invalid_input_returns_none(self, bad):
        assert suggest_correction(bad, VOCAB) is None

    def test_empty_vocabulary_returns_none(self):
        assert suggest_correction("passport", set()) is None

    def test_no_close_term_returns_none(self):
        assert suggest_correction("zzzzzzzz", VOCAB) is None

    def test_short_tokens_only_match_exactly(self):
        assert MIN_CORRECTABLE_LENGTH == 3
        assert suggest_correction("fi", {"fish", "fi"}) == "fi"      # exact
        assert suggest_correction("fi", {"fish", "fix"}) is None     # too short
        assert suggest_correction("ab", {"cd"}) is None

    def test_pure_numbers_are_never_corrected(self):
        assert suggest_correction("143", {"144"}) is None
        assert suggest_correction("143", {"143"}) == "143"

    def test_ties_are_deterministic(self):
        vocab = {"cat", "cut", "cot", "cet"}
        assert {suggest_correction("cit", vocab) for _ in range(5)} == {"cat"}

    def test_closest_term_wins_over_farther_term(self):
        assert suggest_correction("pasport", {"passports", "passport"}) == "passport"

    def test_alias_is_same_callable(self):
        assert did_you_mean is suggest_correction


# --------------------------------------------------------------------------- #
# PrefixTrie
# --------------------------------------------------------------------------- #
class TestPrefixTrie:
    def _trie(self) -> PrefixTrie:
        t = PrefixTrie()
        t.insert("تأجيل", "تأجيل")
        t.insert("تجنيد", "تجنيد")
        t.insert("passport", "passport")
        t.insert("password", "password")
        t.insert("pass", "pass")
        return t

    def test_arabic_prefix_with_hamza_and_english_prefix(self):
        t = self._trie()
        assert t.autocomplete("تأج") == ["تأجيل"]
        assert t.autocomplete("تاج") == ["تأجيل"]
        assert t.autocomplete("pass") == ["pass", "passport", "password"]

    def test_limit_is_respected(self):
        t = self._trie()
        assert len(t.autocomplete("pass", limit=2)) == 2
        assert t.autocomplete("pass", limit=2) == ["pass", "passport"]
        assert t.autocomplete("pass", limit=0) == []
        assert t.autocomplete("pass", limit=-1) == []

    def test_default_limit_is_eight(self):
        t = PrefixTrie()
        for i in range(30):
            t.insert(f"term{i:02d}", f"term{i:02d}")
        assert len(t.autocomplete("term")) == 8

    @pytest.mark.parametrize("bad", ["", "   ", None, 3])
    def test_empty_or_invalid_prefix(self, bad):
        assert self._trie().autocomplete(bad) == []

    def test_unknown_prefix(self):
        assert self._trie().autocomplete("zzz") == []

    def test_case_and_diacritic_insensitive(self):
        t = self._trie()
        assert t.autocomplete("PASS")[0] == "pass"
        assert t.autocomplete("تَأْج") == ["تأجيل"]

    def test_display_label_differs_from_key(self):
        t = PrefixTrie()
        t.insert("fish", "Criminal Record (Fish)")
        assert t.autocomplete("fi") == ["Criminal Record (Fish)"]

    def test_blank_label_falls_back_to_term_and_blank_term_ignored(self):
        t = PrefixTrie()
        t.insert("passport", "  ")
        t.insert("   ", "ignored")
        assert t.autocomplete("pas") == ["passport"]
        assert len(t) == 1

    def test_duplicate_insert_is_idempotent_and_keeps_best_rank(self):
        t = PrefixTrie()
        t.insert_ranked("fish", "Fish", RANK_VOCAB)
        t.insert_ranked("fish", "Fish", RANK_TITLE)
        t.insert_ranked("fish", "Fish", RANK_ALIAS)
        assert len(t) == 1
        t.insert_ranked("fisher", "Fisher", RANK_ALIAS)
        assert t.autocomplete("fis") == ["Fish", "Fisher"]

    def test_rank_order_title_alias_vocab(self):
        t = PrefixTrie()
        t.insert_ranked("passage", "passage", RANK_VOCAB)
        t.insert_ranked("pass alias", "pass alias", RANK_ALIAS)
        t.insert_ranked("passport renewal", "Passport Renewal", RANK_TITLE)
        assert t.autocomplete("pass") == ["Passport Renewal", "pass alias", "passage"]

    def test_phrase_matches_any_word_prefix_and_returns_full_label(self):
        t = PrefixTrie()
        t.insert_phrase("Military Service Postponement", "Military Service Postponement", RANK_TITLE)
        for prefix in ("mil", "serv", "post", "service post"):
            assert t.autocomplete(prefix) == ["Military Service Postponement"]
        assert t.autocomplete("ment") == []  # only word *starts* match

    def test_arabic_definite_article_is_optional(self):
        t = PrefixTrie()
        t.insert_phrase("تأجيل التجنيد", "تأجيل التجنيد", RANK_TITLE)
        for prefix in ("تاج", "التج", "تجن"):
            assert t.autocomplete(prefix) == ["تأجيل التجنيد"]
        t.insert_phrase("ال", "ال", RANK_TITLE)  # lone article: no empty key, no crash
        assert t.autocomplete("ال")[0] in {"ال", "تأجيل التجنيد"}

    def test_labels_are_deduplicated_across_suffixes(self):
        t = PrefixTrie()
        t.insert_phrase("pass pass", "Pass Pass", RANK_TITLE)
        assert t.autocomplete("pass") == ["Pass Pass"]

    def test_franco_variant_is_searched_after_literal_matches(self, monkeypatch):
        monkeypatch.setattr(
            ac, "_transliterate_franco", lambda text: "تاجيل" if text == "ta2gel" else ""
        )
        t = PrefixTrie()
        t.insert_ranked("تاجيل", "تأجيل", RANK_TITLE)
        t.insert_ranked("ta2gel guide", "ta2gel guide", RANK_VOCAB)
        assert t.autocomplete("ta2gel") == ["ta2gel guide", "تأجيل"]
        assert t.autocomplete("ta2gx") == []  # no variant, no literal hit

    def test_franco_transliteration_failure_never_raises(self, monkeypatch):
        def boom(*_a, **_k):
            raise RuntimeError("pipeline broke")

        monkeypatch.setattr(ac, "preprocess_text", boom)
        t = PrefixTrie()
        t.insert("passport", "passport")
        assert t.autocomplete("pass") == ["passport"]


# --------------------------------------------------------------------------- #
# build_trie / build_correction_vocabulary
# --------------------------------------------------------------------------- #
@pytest.fixture
def custom(toy_docs, toy_taxonomy):
    """Two docs / two taxonomy items with known, searchable text."""
    docs = _as_list(toy_docs)
    taxonomy = _as_dict(toy_taxonomy)
    doc = dataclasses.replace(
        docs[0], title_ar="تأجيل التجنيد", title_en="Military Service Postponement"
    )
    first, second = list(taxonomy.values())[:2]
    item_a = dataclasses.replace(
        first,
        name_ar="شهادة الميلاد",
        name_en="Birth Certificate",
        aliases=["قسيمة ميلاد", "birth cert", "shahadet milad"],
    )
    item_b = dataclasses.replace(
        second, name_ar="فيش وتشبيه", name_en="Criminal Record", aliases=["fish w tashbeeh"]
    )
    return [doc], {item_a.doc_id: item_a, item_b.doc_id: item_b}


class TestBuildTrie:
    def test_inserts_titles_doc_names_and_aliases_ar_en(self, toy_index, custom):
        docs, taxonomy = custom
        trie = build_trie(toy_index, docs, taxonomy)

        # procedure titles (AR + EN), reachable from any word start
        assert "تأجيل التجنيد" in trie.autocomplete("تاج", BIG)
        assert "تأجيل التجنيد" in trie.autocomplete("تجن", BIG)
        assert "Military Service Postponement" in trie.autocomplete("mil", BIG)
        assert "Military Service Postponement" in trie.autocomplete("postpone", BIG)

        # canonical document names (AR + EN)
        assert "شهادة الميلاد" in trie.autocomplete("شها", BIG)
        assert "Birth Certificate" in trie.autocomplete("birth", BIG)
        assert "Criminal Record" in trie.autocomplete("crim", BIG)
        assert "فيش وتشبيه" in trie.autocomplete("فيش", BIG)

        # aliases: Arabic, English, Franco-Arabic
        assert "قسيمة ميلاد" in trie.autocomplete("قسي", BIG)
        assert "birth cert" in trie.autocomplete("birth ce", BIG)
        assert "shahadet milad" in trie.autocomplete("shaha", BIG)
        assert "fish w tashbeeh" in trie.autocomplete("fish", BIG)

    def test_titles_and_names_rank_before_aliases(self, toy_index, custom):
        docs, taxonomy = custom
        trie = build_trie(toy_index, docs, taxonomy)
        result = trie.autocomplete("birth", BIG)
        assert result.index("Birth Certificate") < result.index("birth cert")

    def test_every_toy_index_term_is_suggestible(self, toy_index, toy_docs, toy_taxonomy):
        trie = build_trie(toy_index, _as_list(toy_docs), _as_dict(toy_taxonomy))
        vocabulary = toy_index.vocabulary()
        assert vocabulary, "fixture index should not be empty"
        for term in vocabulary:
            assert term in trie.autocomplete(term, BIG), term

    def test_every_toy_title_and_name_is_suggestible(self, toy_index, toy_docs, toy_taxonomy):
        docs, taxonomy = _as_list(toy_docs), _as_dict(toy_taxonomy)
        trie = build_trie(toy_index, docs, taxonomy)
        labels: list[str] = []
        for doc in docs:
            labels += [doc.title_ar, doc.title_en]
        for item in taxonomy.values():
            labels += [item.name_ar, item.name_en, *item.aliases]
        for label in filter(str.strip, labels):
            assert label.strip() in trie.autocomplete(label.strip()[:3], BIG), label

    def test_empty_docs_and_taxonomy_still_serve_vocabulary(self, toy_index):
        trie = build_trie(toy_index, [], {})
        term = sorted(toy_index.vocabulary())[0]
        assert term in trie.autocomplete(term, BIG)

    def test_tolerates_blank_and_dict_shaped_aliases(self, toy_index, toy_taxonomy):
        item = dataclasses.replace(
            list(_as_dict(toy_taxonomy).values())[0],
            aliases={"ar": ["رخصه قياده", ""], "en": ["driving licence", "  "]},
        )
        trie = build_trie(toy_index, [], {item.doc_id: item})
        assert "driving licence" in trie.autocomplete("driv", BIG)
        assert "رخصه قياده" in trie.autocomplete("رخص", BIG)


class TestBuildCorrectionVocabulary:
    def test_contains_index_terms_and_unstemmed_title_words(self, toy_index, custom):
        docs, taxonomy = custom
        vocab = build_correction_vocabulary(toy_index, docs, taxonomy)
        assert toy_index.vocabulary() <= vocab
        assert {"postponement", "military", "service", "birth", "certificate"} <= vocab
        assert {"تاجيل", "تجنيد", "قسيمه", "ميلاد"} <= vocab  # normalised AR words

    def test_end_to_end_did_you_mean(self, toy_index, custom):
        docs, taxonomy = custom
        vocab = build_correction_vocabulary(toy_index, docs, taxonomy)
        assert did_you_mean("postponment", vocab) == "postponement"
        assert did_you_mean("certficate", vocab) == "certificate"
        assert did_you_mean("تاجل", vocab) == "تاجيل"
        assert did_you_mean("qqqqqqqq", vocab) is None


# --------------------------------------------------------------------------- #
# Performance: < 5 ms per autocomplete on a realistic vocabulary
# --------------------------------------------------------------------------- #
def _synthetic_vocabulary(n: int) -> list[str]:
    arabic_roots = ["تاجيل", "جواز", "سفر", "تجنيد", "بطاقه", "رقم", "قومي", "فيش", "شهاده", "رخصه"]
    english_roots = ["passport", "permit", "postpone", "pass", "license", "birth", "record", "national"]
    terms: list[str] = []
    i = 0
    while len(terms) < n:
        terms.append(f"{arabic_roots[i % len(arabic_roots)]}{i}")
        terms.append(f"{english_roots[i % len(english_roots)]}{i}")
        i += 1
    return terms[:n]


@pytest.fixture(scope="module")
def big_trie():
    trie = PrefixTrie()
    for term in _synthetic_vocabulary(6000):  # real corpus is a few thousand terms
        trie.insert(term, term)
    return trie


class TestPerformance:
    @pytest.mark.parametrize("prefix", ["تأج", "pass", "ب", "p"])
    def test_autocomplete_under_5ms(self, big_trie, prefix):
        big_trie.autocomplete(prefix)  # warm-up
        timings = []
        for _ in range(15):
            start = time.perf_counter()
            result = big_trie.autocomplete(prefix, limit=8)
            timings.append(time.perf_counter() - start)
            assert len(result) <= 8
        assert min(timings) < 0.005, f"best of 15 was {min(timings) * 1000:.2f} ms"

    def test_spell_correction_over_6000_terms_is_fast(self):
        vocab = set(_synthetic_vocabulary(6000))
        vocab.add("passport")
        start = time.perf_counter()
        assert suggest_correction("pasport", vocab) == "passport"
        assert time.perf_counter() - start < 0.25


# --------------------------------------------------------------------------- #
# Layer purity / encoding rules
# --------------------------------------------------------------------------- #
def test_module_is_layer_pure_and_utf8_safe():
    source = Path(ac.__file__).read_text(encoding="utf-8")
    import_lines = [
        line.strip() for line in source.splitlines() if line.lstrip().startswith(("import ", "from "))
    ]
    forbidden = ("PySide6", "pyqtgraph", "retrieval", "ui.")
    assert not [line for line in import_lines if any(f in line for f in forbidden)]
    assert "open(" not in source  # no raw file I/O in this module
