"""Autocomplete (PrefixTrie) and bounded Levenshtein spell-correction.

Layer: ``core/`` -- standard library + ``core.models`` + ``core.preprocessing``
only (no PySide6 / pyqtgraph).  The UI calls these pure functions; it never
re-implements normalisation, matching or distance logic.

Public API (frozen names from the contract, plus the issue's alias names)::

    PrefixTrie.insert(term, display_label)            # frozen signature
    PrefixTrie.autocomplete(prefix, limit=8)          # frozen signature
    PrefixTrie.suggest(prefix, limit=8)               # alias of autocomplete
    suggest_correction(token, vocabulary, max_distance=2) -> str | None
    did_you_mean(...)                                 # alias of suggest_correction
    build_trie(index, docs, taxonomy) -> PrefixTrie
    build_correction_vocabulary(index, docs, taxonomy) -> set[str]
    bounded_levenshtein(a, b, max_distance) -> int

Design notes
------------
* Keys are normalised with :func:`core.preprocessing.normalize_arabic`
  (NFKC, diacritics/tatweel stripped, ``أإآ->ا``, ``ى->ي``, ``ة->ه``,
  Arabic-Indic digits -> ASCII) and casefolded, so typing ``تأج`` finds the
  key stored as ``تاجيل``.
* Multi-word titles / names / aliases are indexed once per word-suffix
  (``"passport renewal"`` -> ``"passport renewal"`` and ``"renewal"``) so a
  prefix of *any* word finds the full label.  Words starting with the Arabic
  article ``ال`` are additionally keyed without it.  Only the label is returned.
* Ranking: titles & canonical document names (rank 0) < aliases (rank 1) <
  raw index vocabulary (rank 2); then shorter matched key; then label.
  The ranking is fully deterministic.
* Franco-Arabic: a Latin prefix is *also* transliterated through the query
  pipeline (``is_query=True``, D8) and the Arabic variant is searched as a
  secondary candidate.  Literal matches always rank first.
* Spell correction uses a *bounded* Levenshtein (two-row DP with early exit),
  so a correction over thousands of terms stays in the low milliseconds.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

from core.models import DocTaxonomyItem, InvertedIndexProtocol, ProcedureDoc
from core.preprocessing import normalize_arabic, preprocess_text

__all__ = [
    "DEFAULT_LIMIT",
    "MIN_CORRECTABLE_LENGTH",
    "RANK_ALIAS",
    "RANK_TITLE",
    "RANK_VOCAB",
    "PrefixTrie",
    "bounded_levenshtein",
    "build_correction_vocabulary",
    "build_trie",
    "did_you_mean",
    "normalize_key",
    "suggest_correction",
]

DEFAULT_LIMIT = 8

#: Ranking tiers (lower sorts first).
RANK_TITLE = 0  # procedure titles + canonical document names
RANK_ALIAS = 1  # taxonomy aliases (AR / EN / Franco)
RANK_VOCAB = 2  # raw (possibly stemmed) index vocabulary

#: Tokens shorter than this are only "corrected" when they are an exact match;
#: a 1-2 letter token is within distance 2 of almost everything.
MIN_CORRECTABLE_LENGTH = 3

_WHITESPACE = re.compile(r"\s+")
_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_LATIN_LETTER = re.compile(r"[a-z]")
_ARABIC_ARTICLE = "ال"


# --------------------------------------------------------------------------- #
# Normalisation helpers
# --------------------------------------------------------------------------- #
def normalize_key(text: Any) -> str:
    """Return the canonical trie/vocabulary key for ``text`` (``""`` if unusable)."""
    if not isinstance(text, str):
        return ""
    return _WHITESPACE.sub(" ", normalize_arabic(text).casefold()).strip()


def _transliterate_franco(text: str) -> str:
    """Franco-Arabic -> Arabic via the shared query pipeline (D8).

    No stemming and no synonym expansion: we want the literal transliteration
    of what the user typed, nothing more.  Any failure yields ``""`` so
    autocomplete can never crash the UI on odd input.
    """
    try:
        pairs = preprocess_text(
            text, use_stemmer=False, expand_synonyms=False, is_query=True
        )
    except Exception:  # noqa: BLE001 - autocomplete must never raise
        return ""
    return " ".join(token for token, _weight in pairs)


def _values(items: Any) -> list[Any]:
    """Accept ``list``/``tuple``/``set`` or ``dict`` (its values) defensively."""
    if items is None:
        return []
    if isinstance(items, dict):
        return list(items.values())
    return list(items)


def _iter_aliases(aliases: Any) -> Iterable[str]:
    """Flatten aliases whether stored as a list or as a ``{lang: [..]}`` mapping."""
    if aliases is None:
        return
    if isinstance(aliases, str):
        yield aliases
    elif isinstance(aliases, dict):
        for value in aliases.values():
            yield from _iter_aliases(value)
    else:
        for value in aliases:
            yield from _iter_aliases(value)


# --------------------------------------------------------------------------- #
# Prefix trie
# --------------------------------------------------------------------------- #
class _Node:
    __slots__ = ("children", "entries")

    def __init__(self) -> None:
        self.children: dict[str, _Node] = {}
        #: display label -> best (lowest) rank for this exact key
        self.entries: dict[str, int] = {}


class PrefixTrie:
    """Prefix tree mapping normalised keys to human-readable display labels."""

    def __init__(self) -> None:
        self._root = _Node()
        self._size = 0

    # -- construction ------------------------------------------------------- #
    def insert(self, term: str, display_label: str) -> None:
        """Insert ``term`` (matched) -> ``display_label`` (shown). Vocabulary rank."""
        self.insert_ranked(term, display_label, RANK_VOCAB)

    def insert_ranked(self, term: str, display_label: str, rank: int) -> None:
        """Insert with an explicit ranking tier. Empty keys are ignored."""
        key = normalize_key(term)
        if not key:
            return
        label = display_label.strip() if isinstance(display_label, str) else ""
        if not label:
            label = term.strip()
        node = self._root
        for char in key:
            child = node.children.get(char)
            if child is None:
                child = _Node()
                node.children[char] = child
            node = child
        previous = node.entries.get(label)
        if previous is None:
            node.entries[label] = rank
            self._size += 1
        elif rank < previous:
            node.entries[label] = rank

    def insert_phrase(self, text: str, display_label: str, rank: int) -> None:
        """Insert ``text`` once per word-suffix so any word-prefix finds the label.

        A word starting with the Arabic definite article (``التجنيد``) is also
        keyed without it (``تجنيد``), so users can type the bare word.
        """
        key = normalize_key(text)
        if not key:
            return
        words = key.split(" ")
        for start in range(len(words)):
            suffix = words[start:]
            self.insert_ranked(" ".join(suffix), display_label, rank)
            first = suffix[0]
            if first.startswith(_ARABIC_ARTICLE) and len(first) > len(_ARABIC_ARTICLE) + 1:
                bare = [first[len(_ARABIC_ARTICLE):], *suffix[1:]]
                self.insert_ranked(" ".join(bare), display_label, rank)

    # -- query -------------------------------------------------------------- #
    def autocomplete(self, prefix: str, limit: int = DEFAULT_LIMIT) -> list[str]:
        """Return up to ``limit`` display labels whose key starts with ``prefix``."""
        if not isinstance(limit, int) or limit <= 0:
            return []
        base = normalize_key(prefix)
        if not base:
            return []

        variants = [base]
        if _LATIN_LETTER.search(base):
            alternative = normalize_key(_transliterate_franco(base))
            if alternative and alternative not in variants:
                variants.append(alternative)

        best: dict[str, tuple[int, int, int, str]] = {}
        for variant_index, variant in enumerate(variants):
            node = self._descend(variant)
            if node is not None:
                self._collect(node, len(variant), variant_index, best)

        return [item[3] for item in sorted(best.values())[:limit]]

    #: Issue-name alias.
    suggest = autocomplete

    def __len__(self) -> int:
        """Number of distinct (key, label) pairs stored."""
        return self._size

    # -- internals ---------------------------------------------------------- #
    def _descend(self, key: str) -> _Node | None:
        node = self._root
        for char in key:
            node = node.children.get(char)  # type: ignore[assignment]
            if node is None:
                return None
        return node

    @staticmethod
    def _collect(
        start: _Node,
        start_length: int,
        variant_index: int,
        best: dict[str, tuple[int, int, int, str]],
    ) -> None:
        stack: list[tuple[_Node, int]] = [(start, start_length)]
        while stack:
            node, key_length = stack.pop()
            for label, rank in node.entries.items():
                candidate = (variant_index, rank, key_length, label)
                current = best.get(label)
                if current is None or candidate < current:
                    best[label] = candidate
            for child in node.children.values():
                stack.append((child, key_length + 1))


# --------------------------------------------------------------------------- #
# Bounded Levenshtein + spell correction
# --------------------------------------------------------------------------- #
def bounded_levenshtein(a: str, b: str, max_distance: int) -> int:
    """Levenshtein distance, capped.

    Returns the exact distance when it is ``<= max_distance``; otherwise returns
    ``max_distance + 1`` (callers only need "within bound or not").  A negative
    ``max_distance`` is treated as ``0``.
    """
    bound = max(0, int(max_distance))
    if a == b:
        return 0
    if abs(len(a) - len(b)) > bound:
        return bound + 1
    if len(a) > len(b):
        a, b = b, a
    if not a:  # length difference already checked against the bound
        return len(b)

    previous = list(range(len(a) + 1))
    for j in range(1, len(b) + 1):
        current = [j] + [0] * len(a)
        b_char = b[j - 1]
        row_min = j
        for i in range(1, len(a) + 1):
            cost = 0 if a[i - 1] == b_char else 1
            value = min(previous[i] + 1, current[i - 1] + 1, previous[i - 1] + cost)
            current[i] = value
            if value < row_min:
                row_min = value
        if row_min > bound:
            return bound + 1
        previous = current
    distance = previous[len(a)]
    return distance if distance <= bound else bound + 1


def _common_prefix_length(a: str, b: str) -> int:
    count = 0
    for x, y in zip(a, b):
        if x != y:
            break
        count += 1
    return count


def suggest_correction(
    token: str, vocabulary: set[str], max_distance: int = 2
) -> str | None:
    """Return the closest vocabulary term to ``token`` or ``None``.

    * ``None`` for empty / non-string input, an empty vocabulary, or when no term
      lies within ``max_distance`` edits.
    * An exact (normalised) match returns itself (distance 0).
    * Tokens shorter than :data:`MIN_CORRECTABLE_LENGTH` and pure numbers are only
      returned on exact match; for other tokens the effective bound is also capped
      at ``len(token) // 2`` so short words are not "corrected" into unrelated ones.
    * Ties: smallest distance, then longest shared prefix, then alphabetical --
      deterministic regardless of set iteration order.

    ``vocabulary`` is expected to hold normalised terms (see
    :func:`build_correction_vocabulary`).
    """
    key = normalize_key(token)
    if not key or not vocabulary:
        return None
    if key in vocabulary:
        return key
    if len(key) < MIN_CORRECTABLE_LENGTH or key.isdigit():
        return None

    bound = min(max(0, int(max_distance)), max(1, len(key) // 2))
    best_term: str | None = None
    best_rank: tuple[int, int, str] | None = None
    for term in vocabulary:
        if not isinstance(term, str) or not term:
            continue
        if abs(len(term) - len(key)) > bound:
            continue
        distance = bounded_levenshtein(key, term, bound)
        if distance > bound:
            continue
        rank = (distance, -_common_prefix_length(key, term), term)
        if best_rank is None or rank < best_rank:
            best_rank = rank
            best_term = term
    return best_term


#: Issue-name alias.
did_you_mean = suggest_correction


# --------------------------------------------------------------------------- #
# Builders
# --------------------------------------------------------------------------- #
def build_trie(
    index: InvertedIndexProtocol,
    docs: list[ProcedureDoc],
    taxonomy: dict[str, DocTaxonomyItem],
) -> PrefixTrie:
    """Build the autocomplete trie.

    Inserts, in this ranking order: procedure titles (AR + EN) and canonical
    document names (AR + EN) -> aliases (AR / EN / Franco) -> the index
    vocabulary.  Missing / empty inputs are tolerated.
    """
    trie = PrefixTrie()

    for doc in _values(docs):
        for title in (getattr(doc, "title_ar", ""), getattr(doc, "title_en", "")):
            if isinstance(title, str) and title.strip():
                trie.insert_phrase(title, title, RANK_TITLE)

    for item in _values(taxonomy):
        for name in (getattr(item, "name_ar", ""), getattr(item, "name_en", "")):
            if isinstance(name, str) and name.strip():
                trie.insert_phrase(name, name, RANK_TITLE)
        for alias in _iter_aliases(getattr(item, "aliases", None)):
            if alias.strip():
                trie.insert_phrase(alias, alias, RANK_ALIAS)

    vocabulary = index.vocabulary() if index is not None else set()
    for term in vocabulary:
        if isinstance(term, str) and term:
            trie.insert_ranked(term, term, RANK_VOCAB)

    return trie


def build_correction_vocabulary(
    index: InvertedIndexProtocol,
    docs: list[ProcedureDoc],
    taxonomy: dict[str, DocTaxonomyItem],
) -> set[str]:
    """Vocabulary for :func:`suggest_correction`.

    The index vocabulary (possibly stemmed) plus the *unstemmed* normalised words
    of titles, canonical names and aliases, so a typo of a surface word such as
    ``postponment`` can be corrected to ``postponement``.
    """
    vocabulary: set[str] = set()
    if index is not None:
        vocabulary.update(t for t in index.vocabulary() if isinstance(t, str) and t)

    texts: list[str] = []
    for doc in _values(docs):
        texts.append(getattr(doc, "title_ar", ""))
        texts.append(getattr(doc, "title_en", ""))
    for item in _values(taxonomy):
        texts.append(getattr(item, "name_ar", ""))
        texts.append(getattr(item, "name_en", ""))
        texts.extend(_iter_aliases(getattr(item, "aliases", None)))

    for text in texts:
        key = normalize_key(text)
        if key:
            vocabulary.update(_WORD.findall(key))
    return vocabulary
