"""Dictionary validation tests for MaslahaFinder Issue #2B."""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

from core.paths import get_resource_path

DICT_DIR = get_resource_path("data/dictionaries")
STOPWORDS_AR_PATH = DICT_DIR / "stopwords_ar.txt"
STOPWORDS_EN_PATH = DICT_DIR / "stopwords_en.txt"
FRANCO_MAP_PATH = DICT_DIR / "franco_map.json"
SYNONYMS_PATH = DICT_DIR / "synonyms.json"
STEM_EXCEPTIONS_PATH = DICT_DIR / "stem_exceptions.txt"

_AR_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_AR_DIGIT_TRANS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def _ref_normalize_arabic(text: str) -> str:
    """Reference Arabic normalizer per D6/D7 for dictionary verification."""
    norm = unicodedata.normalize("NFKC", text)
    norm = _AR_DIACRITICS_RE.sub("", norm)
    norm = (
        norm.replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
        .replace("ى", "ي")
        .replace("ة", "ه")
    )
    return norm.translate(_AR_DIGIT_TRANS).strip()


def _read_word_lines(path: Path) -> list[str]:
    assert path.exists(), f"Missing dictionary file: {path}"
    raw_lines = path.read_text(encoding="utf-8").splitlines()
    words: list[str] = []
    for line in raw_lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        words.append(stripped)
    return words


def _load_json_no_duplicate_keys(path: Path) -> dict:
    assert path.exists(), f"Missing dictionary file: {path}"
    raw_text = path.read_text(encoding="utf-8")

    def _check_pairs(pairs: list[tuple[str, object]]) -> dict:
        seen: set[str] = set()
        out: dict = {}
        for key, value in pairs:
            assert key not in seen, f"Duplicate JSON key {key!r} in {path.name}"
            seen.add(key)
            out[key] = value
        return out

    data = json.loads(raw_text, object_pairs_hook=_check_pairs)
    assert isinstance(data, dict)
    return data


class TestArabicAndEnglishStopwords:
    def test_stopwords_ar_dialect_and_formal_coverage(self) -> None:
        words = _read_word_lines(STOPWORDS_AR_PATH)
        assert len(words) == len(set(words)), "Duplicate entries in stopwords_ar.txt"

        word_set = set(words)
        for word in words:
            assert word == _ref_normalize_arabic(word), (
                f"Stopword {word!r} in stopwords_ar.txt is not normalized"
            )

        required_dialect = {
            "عايز",
            "عاوز",
            "ازاي",
            "فين",
            "امتي",
            "ليه",
            "كام",
            "بكام",
            "محتاج",
            "ممكن",
            "يعني",
            "ايه",
            "ده",
            "دي",
            "دول",
            "كده",
            "برضو",
            "عشان",
            "علشان",
            "بتاع",
            "حاجه",
            "دلوقتي",
            "النهارده",
            "حضرتك",
            "طيب",
        }
        present_dialect = word_set & required_dialect
        assert len(present_dialect) >= 15, (
            f"Expected >= 15 Egyptian dialect filler words, found {len(present_dialect)}"
        )

        required_formal = {"في", "من", "علي", "الي", "عن", "مع", "هذا", "هذه", "الذي", "التي"}
        assert required_formal.issubset(word_set), (
            f"Missing formal Arabic stopwords: {required_formal - word_set}"
        )

    def test_stopwords_en_validity(self) -> None:
        words = _read_word_lines(STOPWORDS_EN_PATH)
        assert len(words) >= 50
        assert len(words) == len(set(words)), "Duplicate entries in stopwords_en.txt"
        for word in words:
            assert word == word.lower(), f"English stopword must be lowercase: {word!r}"
        assert {"the", "and", "or", "for", "with", "how", "to", "in", "of"}.issubset(set(words))


class TestFrancoMap:
    def test_franco_rules_and_mappings(self) -> None:
        data = _load_json_no_duplicate_keys(FRANCO_MAP_PATH)

        for section in ("digit_rules", "digraph_rules", "letter_rules", "mappings"):
            assert section in data and isinstance(data[section], dict) and data[section], (
                f"franco_map.json missing non-empty section {section!r}"
            )

        digit_rules: dict[str, str] = data["digit_rules"]
        for digit, expected_ar in {"3": "ع", "7": "ح", "2": "ء", "5": "خ", "6": "ط", "9": "ص"}.items():
            assert digit_rules.get(digit) == expected_ar

        mappings: dict[str, str] = data["mappings"]
        assert len(mappings) >= 60, f"Expected >= 60 Franco mappings, found {len(mappings)}"
        assert mappings.get("tagneed") == "تجنيد"
        assert mappings.get("fish w tashbeeh") == "فيش وتشبيه"

        for franco_key, ar_val in mappings.items():
            assert franco_key == franco_key.strip().lower() and franco_key, (
                f"Invalid Franco key: {franco_key!r}"
            )
            assert isinstance(ar_val, str) and ar_val.strip(), (
                f"Empty Arabic value for Franco key {franco_key!r}"
            )
            assert any("\u0600" <= ch <= "\u06FF" for ch in ar_val), (
                f"Expected Arabic script in Franco mapping {franco_key!r} -> {ar_val!r}"
            )


class TestSynonymsDictionary:
    def test_synonyms_groups_and_disjoint_variants(self) -> None:
        groups = _load_json_no_duplicate_keys(SYNONYMS_PATH)
        assert len(groups) >= 40, f"Expected >= 40 synonym concept groups, found {len(groups)}"

        seen_raw: dict[str, str] = {}
        seen_norm: dict[str, str] = {}

        for group_name, variants in groups.items():
            assert isinstance(variants, list) and len(variants) >= 2, (
                f"Synonym group {group_name!r} must contain at least 2 variants"
            )
            for variant in variants:
                assert isinstance(variant, str) and variant.strip()
                raw_key = variant.strip()
                norm_key = _ref_normalize_arabic(raw_key)

                assert raw_key not in seen_raw, (
                    f"Duplicate raw synonym variant {raw_key!r} in {group_name!r} and {seen_raw[raw_key]!r}"
                )
                assert norm_key not in seen_norm, (
                    f"Duplicate normalized synonym variant {norm_key!r} in {group_name!r} and {seen_norm[norm_key]!r}"
                )
                seen_raw[raw_key] = group_name
                seen_norm[norm_key] = group_name

        # Verify required benchmark concept pairs share a single group
        assert seen_raw["فيش وتشبيه"] == seen_raw["صحيفة الحالة الجنائية"]
        assert seen_raw["باسبور"] == seen_raw["جواز السفر"]


class TestStemExceptions:
    def test_stem_exceptions_count_and_normalization(self) -> None:
        words = _read_word_lines(STEM_EXCEPTIONS_PATH)
        assert len(words) >= 30, f"Expected >= 30 stem exceptions, found {len(words)}"
        assert len(words) == len(set(words)), "Duplicate entries in stem_exceptions.txt"

        for word in words:
            assert len(word) >= 3, f"Stem exception {word!r} shorter than 3 chars"
            assert word == _ref_normalize_arabic(word), (
                f"Stem exception {word!r} must be stored in normalized Arabic form"
            )

        word_set = set(words)
        for required_word in ("وزاره", "وثيقه", "وقت", "جواز"):
            assert required_word in word_set, f"Missing D7 stem exception: {required_word!r}"