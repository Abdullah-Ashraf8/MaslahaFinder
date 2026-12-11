"""Verification suite for Issue #4: Bilingual preprocessing & Two-Function trace."""

from __future__ import annotations

import pytest

from core.models import TraceStep
from core.preprocessing import (
    normalize_arabic,
    preprocess_text,
    stem_token,
    trace_preprocess_text,
)


# ---------------------------------------------------------------------------
# 1. Arabic & Unicode Normalization (D6)
# ---------------------------------------------------------------------------


def test_normalize_arabic_alef_ya_ta_marbuta_and_diacritics() -> None:
    assert normalize_arabic("الإجراءات الحكوميّة") == normalize_arabic("الاجراءات الحكوميه")
    assert normalize_arabic("الإجراءات الحكوميّة") == "الاجراءات الحكوميه"


def test_normalize_arabic_tatweel_and_alef_variants() -> None:
    assert normalize_arabic("مـسـتـخـرج أصل إقرار آلي") == "مستخرج اصل اقرار الي"


def test_normalize_arabic_digits_and_ascii_case() -> None:
    assert normalize_arabic("قانون رقم ١٤٣ لسنة ١٩٩٤ - ID") == "قانون رقم 143 لسنه 1994 - id"


def test_normalize_arabic_nfkc_presentation_forms() -> None:
    assert normalize_arabic("ﬁle ١٢٣") == "file 123"


def test_normalize_arabic_empty_string() -> None:
    assert normalize_arabic("") == ""


# ---------------------------------------------------------------------------
# 2. Safe Light Stemming (D7)
# ---------------------------------------------------------------------------


def test_stem_token_strips_common_prefixes_and_suffixes() -> None:
    assert stem_token("المستندات") == "مستند"
    assert stem_token("والإجراءات") == "اجراء"
    assert stem_token("للمواطنين") == "مواطن"


def test_stem_token_never_returns_fewer_than_three_chars() -> None:
    # Short words or words whose affix removal would leave < 3 chars remain >= 3 chars
    assert len(stem_token("بيت")) >= 3
    assert stem_token("بيت") == "بيت"
    assert len(stem_token("اليد")) >= 3
    assert stem_token("اليد") == "اليد"
    assert len(stem_token("باب")) >= 3


def test_stem_token_respects_explicit_exceptions() -> None:
    exceptions = frozenset({"وزارة", "وثيقة", "وقت"})
    assert stem_token("وزارة", exceptions=exceptions) == "وزاره"
    assert stem_token("وثيقة", exceptions=exceptions) == "وثيقه"
    assert stem_token("وقت", exceptions=exceptions) == "وقت"


def test_preprocess_text_respects_stem_exceptions_dictionary() -> None:
    # Words in data/dictionaries/stem_exceptions.txt (e.g., وزارة) must stay untouched
    result = preprocess_text("وزارة الداخلية", use_stemmer=True, expand_synonyms=False, is_query=False)
    terms = [term for term, _ in result]
    assert "وزاره" in terms


def test_preprocess_text_use_stemmer_false_bypasses_stemming() -> None:
    unstemmed = preprocess_text("المستندات الحكومية", use_stemmer=False, expand_synonyms=False, is_query=False)
    stemmed = preprocess_text("المستندات الحكومية", use_stemmer=True, expand_synonyms=False, is_query=False)
    assert unstemmed == [("المستندات", 1.0), ("الحكوميه", 1.0)]
    assert stemmed == [("مستند", 1.0), ("حكوم", 1.0)]


# ---------------------------------------------------------------------------
# 3. Franco-Arabic & Numeric Guardrails (D8)
# ---------------------------------------------------------------------------


def test_franco_tagneed_maps_to_tajneed_in_query_mode() -> None:
    result = preprocess_text("tagneed", use_stemmer=True, expand_synonyms=False, is_query=True)
    terms = [term for term, _ in result]
    assert "تجنيد" in terms


def test_franco_mixed_alphanumeric_maps_while_pure_numbers_stay_unchanged() -> None:
    # "رقم 143 لسنة 1994" -> pure numbers 143 and 1994 must stay numeric strings
    res_law = preprocess_text("رقم 143 لسنة 1994", use_stemmer=True, expand_synonyms=False, is_query=True)
    terms_law = [term for term, _ in res_law]
    assert "143" in terms_law
    assert "1994" in terms_law

    # Mixed alphanumeric Arabizi "7ala" maps to Arabic, while "1994" does not
    res_mixed = preprocess_text("7ala 1994", use_stemmer=False, expand_synonyms=False, is_query=True)
    terms_mixed = [term for term, _ in res_mixed]
    assert "1994" in terms_mixed
    assert "7ala" not in terms_mixed
    assert any("\u0621" <= ch <= "\u064a" for t in terms_mixed for ch in t)


def test_arabic_indic_digits_in_query_never_map_to_franco_letters() -> None:
    res = preprocess_text("قرار ١٩٩٤ رقم ٣٧", use_stemmer=False, expand_synonyms=False, is_query=True)
    terms = [term for term, _ in res]
    assert "1994" in terms
    assert "37" in terms


# ---------------------------------------------------------------------------
# 4. Query vs. Document Scope Invariants (D8 / D9)
# ---------------------------------------------------------------------------


def test_document_mode_disables_franco_and_synonyms() -> None:
    # With is_query=False (even if expand_synonyms=True is passed), neither Franco nor synonyms run.
    # Note: بطاقة ("بطاقه") is protected in stem_exceptions.txt.
    res = preprocess_text("tagneed بطاقة", use_stemmer=True, expand_synonyms=True, is_query=False)
    assert res == [("tagneed", 1.0), ("بطاقه", 1.0)]
    assert all(weight == 1.0 for _, weight in res)


def test_query_mode_synonym_expansion_weights() -> None:
    # Querying a term with synonyms in synonyms.json adds weight 0.5 expansions after weight 1.0 originals
    res = preprocess_text("فيش", use_stemmer=True, expand_synonyms=True, is_query=True)
    assert res[0] == ("فيش", 1.0)
    synonym_weights = [w for term, w in res if term != "فيش"]
    assert len(synonym_weights) >= 1
    assert all(w == pytest.approx(0.5) for w in synonym_weights)


def test_indexing_position_invariant() -> None:
    # Token position = 0-based index in returned list; all weights == 1.0
    doc_text = "استخراج بطاقة الرقم القومي من السجل المدني"
    tokens = preprocess_text(doc_text, use_stemmer=True, expand_synonyms=False, is_query=False)
    assert len(tokens) > 0
    for idx, (term, weight) in enumerate(tokens):
        assert isinstance(idx, int)
        assert isinstance(term, str) and len(term) > 0
        assert weight == 1.0


# ---------------------------------------------------------------------------
# 5. Bilingual, Mixed-Script, Stopwords & Edge Cases
# ---------------------------------------------------------------------------


def test_mixed_arabic_english_script_preprocessing() -> None:
    res = preprocess_text("تجديد Passport في الجوازات", use_stemmer=True, expand_synonyms=False, is_query=False)
    terms = [term for term, _ in res]
    assert "تجديد" in terms
    assert "passport" in terms
    assert "جواز" in terms
    assert "في" not in terms


def test_empty_and_whitespace_only_strings() -> None:
    assert preprocess_text("", is_query=False) == []
    assert preprocess_text("   \n\t  ", is_query=True) == []


def test_only_stopwords_returns_empty_list() -> None:
    # Common Egyptian dialect & English filler stopwords
    assert preprocess_text("عايز ازاي فين من في", is_query=True) == []
    assert preprocess_text("how to the and of in", is_query=True) == []


def test_punctuation_only_returns_empty_list() -> None:
    assert preprocess_text("؟!.,;:-_()[]{}", is_query=True) == []


# ---------------------------------------------------------------------------
# 6. Two-Function Trace Parity (D3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "use_stemmer", "expand_synonyms", "is_query"),
    [
        ("tagneed 1994", True, True, True),
        ("الإجراءات الحكوميّة", False, False, False),
        ("وزارة الداخلية رقم 143", True, False, True),
        ("", True, True, True),
    ],
)
def test_trace_preprocess_text_matches_preprocess_text(
    text: str,
    use_stemmer: bool,
    expand_synonyms: bool,
    is_query: bool,
) -> None:
    expected = preprocess_text(
        text,
        use_stemmer=use_stemmer,
        expand_synonyms=expand_synonyms,
        is_query=is_query,
    )
    steps = list(
        trace_preprocess_text(
            text,
            use_stemmer=use_stemmer,
            expand_synonyms=expand_synonyms,
            is_query=is_query,
        )
    )

    assert len(steps) == 6
    assert all(isinstance(step, TraceStep) for step in steps)
    assert [step.step_index for step in steps] == list(range(len(steps)))
    assert [step.stage for step in steps] == [
        "normalize",
        "tokenize",
        "franco_transliterate",
        "stopword_filter",
        "stem",
        "synonym_expand",
    ]

    final_pairs = [(t, float(w)) for t, w in steps[-1].payload["weighted_terms"]]
    assert final_pairs == expected


def test_trace_records_use_stemmer_false_accurately() -> None:
    steps = list(trace_preprocess_text("المستندات", use_stemmer=False, expand_synonyms=False, is_query=False))
    stem_step = next(s for s in steps if s.stage == "stem")
    assert stem_step.payload["use_stemmer"] is False
    assert stem_step.payload["tokens"] == ["المستندات"]