"""Bilingual (Arabic, English, Egyptian Franco-Arabic) text preprocessing pipeline.

Implements Issues #4 & #5 (Decisions D6–D9):
- NFKC Unicode normalization, diacritic/tatweel removal, Alef/Ya/Ta-Marbuta unification,
  and Arabic-Indic digit normalization.
- Safe light stemming with minimum stem length >= 3 and stem_exceptions.txt protection.
- Query-only Franco-Arabic transliteration (mixed alphanumeric Latin tokens only; pure
  numbers like 143 and 1994 are never mapped to letters).
- Query-only weighted synonym expansion (original = 1.0, synonym = 0.5).
- Paired Two-Function pattern (`preprocess_text` + `trace_preprocess_text`).
- PrefixTrie autocomplete and Levenshtein spelling correction (`suggest_correction`, `build_trie`).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator
from functools import lru_cache
import json
import re
import unicodedata
from typing import Any

from core.models import DocTaxonomyItem, InvertedIndexProtocol, ProcedureDoc, TraceStep
from core.paths import get_resource_path

__all__ = [
    "normalize_arabic",
    "stem_token",
    "preprocess_text",
    "trace_preprocess_text",
    "PrefixTrie",
    "suggest_correction",
    "build_trie",
]

# Arabic diacritics (tashkeel + superscript alef) and tatweel (kashida)
_DIACRITICS_AND_TATWEEL_RE = re.compile(r"[\u0640\u064B-\u065F\u0670]")

# Letter unification table: Alef variants -> ا, Alef Maksura -> ي, Ta Marbuta -> ه
_ARABIC_CHAR_MAP = str.maketrans(
    {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ٱ": "ا",
        "ى": "ي",
        "ة": "ه",
    }
)

# Arabic-Indic (٠-٩) and Extended Arabic-Indic (۰-۹) digits -> ASCII 0-9
_DIGIT_MAP = str.maketrans(
    {
        "٠": "0",
        "١": "1",
        "٢": "2",
        "٣": "3",
        "٤": "4",
        "٥": "5",
        "٦": "6",
        "٧": "7",
        "٨": "8",
        "٩": "9",
        "۰": "0",
        "۱": "1",
        "۲": "2",
        "۳": "3",
        "۴": "4",
        "۵": "5",
        "۶": "6",
        "۷": "7",
        "۸": "8",
        "۹": "9",
    }
)

# Matches contiguous runs of ASCII letters/digits and Arabic base letters
_TOKEN_RE = re.compile(r"[0-9A-Za-z\u0621-\u064A]+")
_ARABIC_WORD_RE = re.compile(r"^[\u0621-\u064A]+$")
_LATIN_WORD_RE = re.compile(r"^[0-9a-z]+$")

# Ordered Arabic prefixes and suffixes for safe light stemming (longest first)
_ARABIC_PREFIXES: tuple[str, ...] = (
    "وال",
    "بال",
    "كال",
    "فال",
    "لل",
    "ال",
    "و",
    "ف",
    "ب",
    "ك",
    "ل",
)

_ARABIC_SUFFIXES: tuple[str, ...] = (
    "ات",
    "ون",
    "ين",
    "ان",
    "هم",
    "هن",
    "كم",
    "كن",
    "ها",
    "يه",
    "ه",
    "ي",
)

# Default Arabizi character/digraph fallbacks (supplemented by franco_map.json)
_DEFAULT_FRANCO_DIGRAPHS: tuple[tuple[str, str], ...] = (
    ("sh", "ش"),
    ("kh", "خ"),
    ("gh", "غ"),
    ("th", "ث"),
    ("ch", "ش"),
    ("aa", "ا"),
    ("ee", "ي"),
    ("oo", "و"),
    ("ou", "و"),
    ("ei", "ي"),
)

_DEFAULT_FRANCO_CHARS: dict[str, str] = {
    "2": "ء",
    "3": "ع",
    "4": "ذ",
    "5": "خ",
    "6": "ط",
    "7": "ح",
    "8": "ق",
    "9": "ص",
    "a": "ا",
    "b": "ب",
    "c": "ك",
    "d": "د",
    "e": "ي",
    "f": "ف",
    "g": "ج",
    "h": "ه",
    "i": "ي",
    "j": "ج",
    "k": "ك",
    "l": "ل",
    "m": "م",
    "n": "ن",
    "o": "و",
    "p": "ب",
    "q": "ق",
    "r": "ر",
    "s": "س",
    "t": "ت",
    "u": "و",
    "v": "ف",
    "w": "و",
    "x": "كس",
    "y": "ي",
    "z": "ز",
}


def normalize_arabic(text: str) -> str:
    """Normalize Arabic, digits, and ASCII case deterministically (Decision D6).

    Order:
    1. Unicode NFKC normalization
    2. Strip Arabic diacritics ([\\u064B-\\u065F\\u0670]) and tatweel (ـ)
    3. Unify أ/إ/آ/ٱ -> ا, ى -> ي, ة -> ه
    4. Convert Arabic-Indic digits (٠-٩, ۰-۹) -> 0-9
    5. Lowercase ASCII characters
    """
    if not text:
        return ""
    normalized = unicodedata.normalize("NFKC", text)
    normalized = _DIACRITICS_AND_TATWEEL_RE.sub("", normalized)
    normalized = normalized.translate(_ARABIC_CHAR_MAP)
    normalized = normalized.translate(_DIGIT_MAP)
    return normalized.lower()


def _load_word_set(relative_path: str) -> frozenset[str]:
    """Read a UTF-8 newline-delimited word list, ignoring blank lines and # comments."""
    path = get_resource_path(relative_path)
    if not path.is_file():
        return frozenset()
    words: set[str] = set()
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        norm = normalize_arabic(line)
        if norm:
            words.add(norm)
    return frozenset(words)


@lru_cache(maxsize=1)
def _get_stopwords() -> frozenset[str]:
    """Load and cache normalized Arabic and English stopwords."""
    ar_words = _load_word_set("data/dictionaries/stopwords_ar.txt")
    en_words = _load_word_set("data/dictionaries/stopwords_en.txt")
    return ar_words | en_words


@lru_cache(maxsize=1)
def _get_stem_exceptions() -> frozenset[str]:
    """Load and cache normalized stemmer exception words."""
    return _load_word_set("data/dictionaries/stem_exceptions.txt")


@lru_cache(maxsize=1)
def _get_franco_resources() -> tuple[dict[str, str], tuple[tuple[str, str], ...], dict[str, str]]:
    """Load and cache Franco-Arabic word mappings and character/digraph rules."""
    word_map: dict[str, str] = {}
    char_map: dict[str, str] = dict(_DEFAULT_FRANCO_CHARS)
    digraph_map: dict[str, str] = dict(_DEFAULT_FRANCO_DIGRAPHS)

    path = get_resource_path("data/dictionaries/franco_map.json")
    if path.is_file():
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            word_sections = ("words", "phrases", "word_map", "mappings", "vocabulary")
            found_structured = False
            for section in word_sections:
                sub = raw.get(section)
                if isinstance(sub, dict):
                    found_structured = True
                    for k, v in sub.items():
                        if isinstance(k, str) and isinstance(v, str):
                            nk = normalize_arabic(k).strip()
                            nv = normalize_arabic(v).strip()
                            if nk and nv:
                                word_map[nk] = nv

            for char_section in ("chars", "char_map", "letters", "rules", "letter_rules"):
                sub = raw.get(char_section)
                if isinstance(sub, dict):
                    found_structured = True
                    for k, v in sub.items():
                        if isinstance(k, str) and isinstance(v, str):
                            lk = k.strip().lower()
                            nv = normalize_arabic(v).strip()
                            if len(lk) == 1 and nv:
                                char_map[lk] = nv
                            elif len(lk) > 1 and nv:
                                digraph_map[lk] = nv

            if not found_structured:
                for k, v in raw.items():
                    if not isinstance(k, str) or not isinstance(v, str) or k.startswith("_"):
                        continue
                    lk = normalize_arabic(k).strip()
                    nv = normalize_arabic(v).strip()
                    if not lk or not nv:
                        continue
                    if len(lk) == 1 and not lk.isdigit():
                        char_map[lk] = nv
                    else:
                        word_map[lk] = nv

    ordered_digraphs = tuple(
        sorted(digraph_map.items(), key=lambda item: (-len(item[0]), item[0]))
    )
    return word_map, ordered_digraphs, char_map


@lru_cache(maxsize=1)
def _get_synonym_groups() -> tuple[frozenset[str], ...]:
    """Load and cache normalized concept-grouped synonym sets from synonyms.json."""
    path = get_resource_path("data/dictionaries/synonyms.json")
    if not path.is_file():
        return ()

    raw = json.loads(path.read_text(encoding="utf-8"))
    raw_groups: list[list[str]] = []

    if isinstance(raw, list):
        for entry in raw:
            if isinstance(entry, list):
                raw_groups.append([x for x in entry if isinstance(x, str)])
            elif isinstance(entry, dict):
                for key in ("terms", "synonyms", "words", "variants"):
                    val = entry.get(key)
                    if isinstance(val, list):
                        raw_groups.append([x for x in val if isinstance(x, str)])
                        break
    elif isinstance(raw, dict):
        groups_val = raw.get("groups") or raw.get("concepts") or raw.get("synonyms")
        if isinstance(groups_val, list):
            for entry in groups_val:
                if isinstance(entry, list):
                    raw_groups.append([x for x in entry if isinstance(x, str)])
                elif isinstance(entry, dict):
                    for key in ("terms", "synonyms", "words", "variants"):
                        val = entry.get(key)
                        if isinstance(val, list):
                            raw_groups.append([x for x in val if isinstance(x, str)])
                            break
        else:
            for key, val in raw.items():
                if key.startswith("_"):
                    continue
                if isinstance(val, list):
                    raw_groups.append([key, *[x for x in val if isinstance(x, str)]])
                elif isinstance(val, dict):
                    terms = val.get("terms") or val.get("synonyms") or val.get("words")
                    if isinstance(terms, list):
                        raw_groups.append([key, *[x for x in terms if isinstance(x, str)]])

    groups: list[frozenset[str]] = []
    for grp in raw_groups:
        normalized_terms: set[str] = set()
        for item in grp:
            norm_item = normalize_arabic(item).strip()
            if norm_item:
                normalized_terms.add(norm_item)
        if len(normalized_terms) >= 2:
            groups.append(frozenset(normalized_terms))
    return tuple(groups)


def _is_franco_candidate(token: str) -> bool:
    """Return True only for tokens that are genuinely Franco-Arabic (Arabizi).

    Pure numbers (e.g., '143', '1994') return False so digits are never mapped to
    letters (D8).  Pure English words are also left untouched unless they are an
    explicit Franco mapping (e.g. ``passport``, ``tagneed``) or contain an
    Arabizi digit (e.g. ``7ala``); otherwise transliterating every Latin word
    corrupts ordinary English queries such as ``renewal`` or ``criminal record``.
    """
    if not token or not _LATIN_WORD_RE.fullmatch(token):
        return False
    if not any("a" <= ch <= "z" for ch in token):
        return False

    word_map, _digraphs, _char_map = _get_franco_resources()
    if token in word_map:
        return True
    return any(ch in "2356789" for ch in token)


def _transliterate_franco_token(token: str) -> list[str]:
    """Transliterate a single normalized Franco-Arabic token into normalized Arabic token(s).

    Only called when `is_query=True` and `_is_franco_candidate(token)` holds.
    """
    word_map, digraphs, char_map = _get_franco_resources()

    if token in word_map:
        mapped = normalize_arabic(word_map[token])
        return _TOKEN_RE.findall(mapped)

    buf: list[str] = []
    idx = 0
    n = len(token)
    while idx < n:
        matched_digraph = False
        for dg, ar_val in digraphs:
            if token.startswith(dg, idx):
                buf.append(ar_val)
                idx += len(dg)
                matched_digraph = True
                break
        if matched_digraph:
            continue
        ch = token[idx]
        buf.append(char_map.get(ch, ch))
        idx += 1

    mapped = normalize_arabic("".join(buf))
    tokens = _TOKEN_RE.findall(mapped)
    return tokens if tokens else [token]


def stem_token(token: str, *, exceptions: frozenset[str] = frozenset()) -> str:
    """Apply safe light stemming to a single token (Decision D7).

    Invariants:
    - Normalizes the input token first.
    - Never stems any token present in `exceptions` (normalized).
    - Never returns a stem shorter than 3 characters (unless the input itself was < 3 chars).
    """
    norm = normalize_arabic(token).strip()
    if not norm:
        return ""

    normalized_exceptions = {normalize_arabic(ex).strip() for ex in exceptions if ex}
    if norm in normalized_exceptions or len(norm) < 4:
        return norm

    if _ARABIC_WORD_RE.fullmatch(norm):
        stem = norm
        for prefix in _ARABIC_PREFIXES:
            if stem.startswith(prefix) and len(stem) - len(prefix) >= 3:
                candidate = stem[len(prefix) :]
                if candidate in normalized_exceptions:
                    return candidate
                stem = candidate
                break

        for suffix in _ARABIC_SUFFIXES:
            if stem.endswith(suffix) and len(stem) - len(suffix) >= 3:
                candidate = stem[: -len(suffix)]
                if candidate in normalized_exceptions:
                    return candidate
                stem = candidate
                break

        return stem if len(stem) >= 3 else norm

    # Minimal safe plural reduction for English tokens (preserves >= 3 chars)
    if norm.isalpha() and norm.isascii() and len(norm) >= 4:
        if norm.endswith("ies") and len(norm) - 3 >= 3:
            return norm[:-3] + "y"
        if norm.endswith("s") and not norm.endswith(("ss", "us", "is")) and len(norm) - 1 >= 3:
            return norm[:-1]

    return norm


def _expand_query_synonyms(
    stemmed_tokens: list[str],
    *,
    use_stemmer: bool,
    stopwords: frozenset[str],
    exceptions: frozenset[str],
) -> list[tuple[str, float]]:
    """Expand normalized/stemmed query tokens with concept synonyms at weight 0.5 (Decision D8)."""
    weighted: list[tuple[str, float]] = [(tok, 1.0) for tok in stemmed_tokens]
    seen: set[str] = set(stemmed_tokens)
    synonym_groups = _get_synonym_groups()

    if not synonym_groups or not stemmed_tokens:
        return weighted

    member_to_groups: dict[str, list[frozenset[str]]] = {}
    for group in synonym_groups:
        for raw_member in group:
            for sub_tok in _TOKEN_RE.findall(raw_member):
                if sub_tok in stopwords:
                    continue
                key = stem_token(sub_tok, exceptions=exceptions) if use_stemmer else sub_tok
                if key:
                    member_to_groups.setdefault(key, []).append(group)

    for tok in stemmed_tokens:
        # English queries already match the bilingual English index fields; expanding
        # them through Arabic concept groups adds generic terms (e.g. "certificate"
        # pulls in marriage/graduation/death groups) and destroys ranking precision.
        if not _ARABIC_WORD_RE.fullmatch(tok):
            continue
        for group in member_to_groups.get(tok, ()):
            for candidate_phrase in group:
                for sub_tok in _TOKEN_RE.findall(candidate_phrase):
                    if not sub_tok or sub_tok in stopwords:
                        continue
                    syn_term = stem_token(sub_tok, exceptions=exceptions) if use_stemmer else sub_tok
                    if syn_term and syn_term not in seen:
                        seen.add(syn_term)
                        weighted.append((syn_term, 0.5))

    return weighted


def _run_preprocess_pipeline(
    text: str,
    *,
    use_stemmer: bool = True,
    expand_synonyms: bool = True,
    is_query: bool = False,
) -> Iterator[TraceStep]:
    """Shared generator driving both `preprocess_text` and `trace_preprocess_text` (D3)."""
    step_idx = 0
    stopwords = _get_stopwords()

    normalized = normalize_arabic(text)
    yield TraceStep(
        step_index=step_idx,
        stage="normalize",
        description="Applied NFKC, stripped diacritics/tatweel, unified Arabic letters and digits.",
        payload={"raw": text, "normalized": normalized},
    )
    step_idx += 1

    raw_tokens = _TOKEN_RE.findall(normalized)
    yield TraceStep(
        step_index=step_idx,
        stage="tokenize",
        description="Extracted alphanumeric and Arabic script tokens.",
        payload={"tokens": list(raw_tokens), "count": len(raw_tokens)},
    )
    step_idx += 1

    # Filter out direct English/Arabic stopwords BEFORE Franco transliteration so English
    # stopwords like "how", "to", "the", "in" are not transliterated into Arabic words.
    pre_filtered_tokens = [tok for tok in raw_tokens if tok not in stopwords]
    removed_pre_stopwords = [tok for tok in raw_tokens if tok in stopwords]

    # Stage 3: Franco-Arabic transliteration (ONLY when is_query=True; D8/D9)
    if is_query:
        franco_tokens: list[str] = []
        mappings_applied: dict[str, list[str]] = {}
        for tok in pre_filtered_tokens:
            if _is_franco_candidate(tok):
                mapped_list = _transliterate_franco_token(tok)
                franco_tokens.extend(mapped_list)
                if mapped_list != [tok]:
                    mappings_applied[tok] = mapped_list
            else:
                franco_tokens.append(tok)
        yield TraceStep(
            step_index=step_idx,
            stage="franco_transliterate",
            description="Transliterated query Franco-Arabic tokens while leaving pure numbers untouched.",
            payload={
                "applied": True,
                "mappings": mappings_applied,
                "tokens": list(franco_tokens),
            },
        )
    else:
        franco_tokens = list(pre_filtered_tokens)
        yield TraceStep(
            step_index=step_idx,
            stage="franco_transliterate",
            description="Skipped Franco-Arabic transliteration because is_query=False.",
            payload={"applied": False, "tokens": list(franco_tokens)},
        )
    step_idx += 1

    # Stage 4: Post-transliteration stopword removal (catches Franco stopwords like 3ayez/ezay)
    filtered_tokens = [tok for tok in franco_tokens if tok not in stopwords]
    removed_stopwords = removed_pre_stopwords + [tok for tok in franco_tokens if tok in stopwords]
    yield TraceStep(
        step_index=step_idx,
        stage="stopword_filter",
        description="Removed Arabic and English stopwords.",
        payload={
            "tokens": list(filtered_tokens),
            "removed": removed_stopwords,
        },
    )
    step_idx += 1

    # Stage 5: Safe light stemming (D7)
    exceptions = _get_stem_exceptions()
    if use_stemmer:
        stemmed_tokens = [stem_token(tok, exceptions=exceptions) for tok in filtered_tokens]
        yield TraceStep(
            step_index=step_idx,
            stage="stem",
            description="Applied safe light stemmer (min stem length >= 3, respecting stem_exceptions.txt).",
            payload={
                "use_stemmer": True,
                "tokens": list(stemmed_tokens),
            },
        )
    else:
        stemmed_tokens = list(filtered_tokens)
        yield TraceStep(
            step_index=step_idx,
            stage="stem",
            description="Bypassed stemming because use_stemmer=False.",
            payload={
                "use_stemmer": False,
                "tokens": list(stemmed_tokens),
            },
        )
    step_idx += 1

    # Stage 6: Weighted synonym expansion (ONLY when is_query=True and expand_synonyms=True; D8/D9)
    if is_query and expand_synonyms:
        output_pairs = _expand_query_synonyms(
            stemmed_tokens,
            use_stemmer=use_stemmer,
            stopwords=stopwords,
            exceptions=exceptions,
        )
        added_synonyms = [term for term, w in output_pairs if w < 1.0]
        yield TraceStep(
            step_index=step_idx,
            stage="synonym_expand",
            description="Expanded query terms with concept synonyms (original=1.0, synonym=0.5).",
            payload={
                "applied": True,
                "added_synonyms": added_synonyms,
                "weighted_terms": [list(pair) for pair in output_pairs],
            },
        )
    else:
        output_pairs = [(tok, 1.0) for tok in stemmed_tokens]
        yield TraceStep(
            step_index=step_idx,
            stage="synonym_expand",
            description="Skipped synonym expansion (requires is_query=True and expand_synonyms=True).",
            payload={
                "applied": False,
                "weighted_terms": [list(pair) for pair in output_pairs],
            },
        )


def preprocess_text(
    text: str,
    *,
    use_stemmer: bool = True,
    expand_synonyms: bool = True,
    is_query: bool = False,
) -> list[tuple[str, float]]:
    """Preprocess document or query text into `(term, weight)` pairs (Decisions D6–D9)."""
    last_step: TraceStep | None = None
    for step in _run_preprocess_pipeline(
        text,
        use_stemmer=use_stemmer,
        expand_synonyms=expand_synonyms,
        is_query=is_query,
    ):
        last_step = step

    if last_step is None:
        return []
    return [(str(term), float(weight)) for term, weight in last_step.payload["weighted_terms"]]


def trace_preprocess_text(
    text: str,
    *,
    use_stemmer: bool = True,
    expand_synonyms: bool = True,
    is_query: bool = False,
) -> Iterator[TraceStep]:
    """Yield step-by-step `TraceStep` objects matching `preprocess_text` (Decision D3)."""
    yield from _run_preprocess_pipeline(
        text,
        use_stemmer=use_stemmer,
        expand_synonyms=expand_synonyms,
        is_query=is_query,
    )


# --------------------------------------------------------------------------- #
# Issue #5: PrefixTrie Autocomplete & Levenshtein "Did you mean?"
# --------------------------------------------------------------------------- #
class _TrieNode:
    """Internal node for `PrefixTrie`."""

    __slots__ = ("children", "labels")

    def __init__(self) -> None:
        self.children: dict[str, _TrieNode] = {}
        self.labels: list[str] = []


class PrefixTrie:
    """In-memory prefix trie supporting normalized Arabic & English autocomplete."""

    def __init__(self) -> None:
        self._root = _TrieNode()

    def insert(self, term: str, display_label: str | None = None) -> None:
        """Index ``term`` (normalized) and associate ``display_label`` at its leaf."""
        raw_term = (term or "").strip()
        if not raw_term:
            return
        key = normalize_arabic(raw_term).strip()
        if not key:
            return

        label = (
            display_label.strip()
            if (display_label is not None and display_label.strip())
            else raw_term
        )

        node = self._root
        for ch in key:
            nxt = node.children.get(ch)
            if nxt is None:
                nxt = _TrieNode()
                node.children[ch] = nxt
            node = nxt

        if label not in node.labels:
            node.labels.append(label)

    def autocomplete(self, prefix: str, limit: int = 8) -> list[str]:
        """Return up to ``limit`` display labels matching ``prefix`` in BFS order."""
        if limit <= 0:
            return []
        key = normalize_arabic((prefix or "").strip()).strip()
        if not key:
            return []

        node = self._root
        for ch in key:
            nxt = node.children.get(ch)
            if nxt is None:
                return []
            node = nxt

        results: list[str] = []
        seen: set[str] = set()
        queue: deque[_TrieNode] = deque([node])

        while queue and len(results) < limit:
            curr = queue.popleft()
            for lbl in curr.labels:
                if lbl not in seen:
                    seen.add(lbl)
                    results.append(lbl)
                    if len(results) >= limit:
                        return results
            for ch in sorted(curr.children.keys()):
                queue.append(curr.children[ch])

        return results


def _levenshtein_distance(source: str, target: str) -> int:
    """Compute exact Levenshtein edit distance between two strings."""
    if source == target:
        return 0
    if not source:
        return len(target)
    if not target:
        return len(source)

    if len(source) < len(target):
        source, target = target, source

    previous_row = list(range(len(target) + 1))
    for i, s_char in enumerate(source, start=1):
        current_row = [i]
        for j, t_char in enumerate(target, start=1):
            insert_cost = current_row[j - 1] + 1
            delete_cost = previous_row[j] + 1
            replace_cost = previous_row[j - 1] + (0 if s_char == t_char else 1)
            current_row.append(min(insert_cost, delete_cost, replace_cost))
        previous_row = current_row
    return previous_row[-1]


def suggest_correction(
    token: str,
    vocabulary: set[str],
    max_distance: int = 2,
) -> str | None:
    """Return the closest vocabulary term within ``max_distance`` edits, or ``None``."""
    raw = (token or "").strip()
    norm_token = normalize_arabic(raw).strip()
    if not norm_token or not vocabulary or max_distance < 0:
        return None

    if raw in vocabulary:
        return raw
    if norm_token in vocabulary:
        return norm_token
    if max_distance > 0:
        stemmed_token = stem_token(norm_token, exceptions=_get_stem_exceptions())
        if stemmed_token and stemmed_token in vocabulary:
            return raw

    best_candidate: str | None = None

    for candidate in sorted(vocabulary):
        norm_cand = normalize_arabic(candidate).strip()
        if not norm_cand:
            continue
        if abs(len(norm_cand) - len(norm_token)) > max_distance:
            continue
        dist = _levenshtein_distance(norm_token, norm_cand)
        if dist < best_distance:
            best_distance = dist
            best_candidate = candidate
            if dist == 0:
                break

    return best_candidate if best_distance <= max_distance else None


def build_trie(
    index: InvertedIndexProtocol,
    docs: list[ProcedureDoc] | dict[str, ProcedureDoc],
    taxonomy: dict[str, DocTaxonomyItem] | list[DocTaxonomyItem],
) -> PrefixTrie:
    """Populate a `PrefixTrie` from procedure titles, taxonomy names/aliases, and index terms."""
    trie = PrefixTrie()

    doc_iterable: Any = docs.values() if isinstance(docs, dict) else docs
    for doc in doc_iterable:
        if doc.title_ar:
            trie.insert(doc.title_ar, doc.title_ar)
        if doc.title_en:
            trie.insert(doc.title_en, doc.title_en)

    tax_iterable: Any = taxonomy.values() if isinstance(taxonomy, dict) else taxonomy
    for item in tax_iterable:
        if item.name_ar:
            trie.insert(item.name_ar, item.name_ar)
        if item.name_en:
            trie.insert(item.name_en, item.name_en)
        for alias in item.aliases:
            if alias:
                trie.insert(alias, alias)

    if index is not None:
        for term in sorted(index.vocabulary()):
            if term:
                trie.insert(term, term)

    return trie