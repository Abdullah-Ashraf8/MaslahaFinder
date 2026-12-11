"""Positional, field-weighted inverted index (Issue #6).

Layer: ``core/`` -- standard library, ``core.models``, ``core.paths`` and
``core.preprocessing`` only (no PySide6 / pyqtgraph / retrieval).

Public API::

    InvertedIndex                      # satisfies InvertedIndexProtocol
    build_index(docs, taxonomy, use_stemmer=True) -> InvertedIndex
    trace_build_index(docs, taxonomy, use_stemmer=True) -> Iterator[TraceStep]
    save_index(index, path) / load_index(path)
    default_index_cache_path() -> Path           # under get_user_data_dir()
    corpus_fingerprint(docs, taxonomy, use_stemmer=True) -> str
    document_field_texts / tokenize_document     # shared by build + trace + tests

Rules implemented
-----------------
* **D1 field boosts**: title 3.0, required_docs 2.5, authority 2.0, steps 1.0,
  fees_and_time 1.0, legal_basis 1.0.  There is no ``synonyms`` field.
* **D9 raw positional invariants**: indexing calls
  ``preprocess_text(text, use_stemmer=..., expand_synonyms=False, is_query=False)``;
  a token's position is its 0-based index in that field's returned list; for every
  posting ``tf == sum(field_tfs.values()) == len(positions)`` (raw, un-boosted
  counts, enforced at construction).  ``positions`` lists title positions first,
  then the other fields in :data:`FIELD_ORDER`.
* **D2 boost inside the log**: ``tf_w(t,d) = sum(W_f * tf(t,d,f))``;
  document weight ``w(t,d) = 1 + log10(tf_w)`` (``tf_w > 0``);
  ``dl_w(d) = sum(W_f * len_f(d))``; ``avg_doc_length = mean(dl_w)``.
* **D5 TF-IDF idf**: ``log10(N/df)`` when ``df > 0`` else ``0.0`` (``df == N`` -> 0.0).
* ``doc_norm(d)`` is the L2 norm of the *no-idf* vector ``w(t,d)`` (documents are
  length-normalised, the query carries idf: cosine = dot / (||q|| * ||d||)).
  ``doc_vector(d, with_idf=True)`` is ``w(t,d) * idf(t)`` (used by Rocchio).
  Everything is precomputed once at construction.

Field text assembly (single place to change: :func:`document_field_texts`)
-------------------------------------------------------------------------
``title`` = title_ar + title_en; ``required_docs`` = canonical names (AR + EN) of
every id in ``required_doc_ids`` found in the taxonomy; ``authority``, ``steps``,
``fees_and_time``, ``legal_basis`` = the like-named ProcedureDoc fields.
Taxonomy *aliases* are not indexed (they act through query-time expansion).
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from core.models import (
    DocTaxonomyItem,
    IndexStats,
    Posting,
    ProcedureDoc,
    TraceStep,
)
from core.paths import user_data_path
from core.preprocessing import preprocess_text

__all__ = [
    "DEFAULT_FIELD_BOOSTS",
    "FIELD_ORDER",
    "INDEX_CACHE_FILENAME",
    "INDEX_FORMAT_VERSION",
    "InvertedIndex",
    "build_index",
    "corpus_fingerprint",
    "default_index_cache_path",
    "document_field_texts",
    "load_index",
    "save_index",
    "tokenize_document",
    "trace_build_index",
]

#: Canonical field order (also the order positions are concatenated in).
FIELD_ORDER: tuple[str, ...] = (
    "title",
    "required_docs",
    "authority",
    "steps",
    "fees_and_time",
    "legal_basis",
)

#: D1 field boosts.
DEFAULT_FIELD_BOOSTS: dict[str, float] = {
    "title": 3.0,
    "required_docs": 2.5,
    "authority": 2.0,
    "steps": 1.0,
    "fees_and_time": 1.0,
    "legal_basis": 1.0,
}

INDEX_FORMAT_VERSION = 1
INDEX_CACHE_FILENAME = "index_cache.json"


# --------------------------------------------------------------------------- #
# Field text + tokenisation (shared by build_index, trace_build_index, tests)
# --------------------------------------------------------------------------- #
def _flatten_text(value: Any) -> str:
    """Turn str / list / dict / None / scalar into one whitespace-joined string."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        return " ".join(p for p in (_flatten_text(v) for v in value.values()) if p)
    if isinstance(value, (list, tuple)):
        return " ".join(p for p in (_flatten_text(v) for v in value) if p)
    return str(value)


def document_field_texts(
    doc: ProcedureDoc, taxonomy: Mapping[str, DocTaxonomyItem] | None
) -> dict[str, str]:
    """Raw (un-normalised) text of every indexed field of ``doc``."""
    taxonomy = taxonomy or {}
    required_parts: list[str] = []
    for required_id in getattr(doc, "required_doc_ids", None) or []:
        item = taxonomy.get(required_id)
        if item is None:
            continue
        required_parts.append(_flatten_text(getattr(item, "name_ar", "")))
        required_parts.append(_flatten_text(getattr(item, "name_en", "")))
    return {
        "title": _flatten_text([getattr(doc, "title_ar", ""), getattr(doc, "title_en", "")]),
        "required_docs": " ".join(p for p in required_parts if p),
        "authority": _flatten_text(getattr(doc, "authority", "")),
        "steps": _flatten_text(getattr(doc, "steps", "")),
        "fees_and_time": _flatten_text(getattr(doc, "fees_and_time", "")),
        "legal_basis": _flatten_text(getattr(doc, "legal_basis", "")),
    }


def tokenize_document(
    doc: ProcedureDoc,
    taxonomy: Mapping[str, DocTaxonomyItem] | None,
    use_stemmer: bool = True,
) -> dict[str, list[str]]:
    """Index-time tokens per field (D9: no synonyms, no Franco, weights dropped)."""
    texts = document_field_texts(doc, taxonomy)
    tokens: dict[str, list[str]] = {}
    for field_name in FIELD_ORDER:
        text = texts.get(field_name, "")
        if not text.strip():
            tokens[field_name] = []
            continue
        pairs = preprocess_text(
            text, use_stemmer=use_stemmer, expand_synonyms=False, is_query=False
        )
        tokens[field_name] = [token for token, _weight in pairs if token]
    return tokens


def _tokenize_corpus(
    docs: list[ProcedureDoc],
    taxonomy: Mapping[str, DocTaxonomyItem] | None,
    use_stemmer: bool,
) -> dict[str, dict[str, list[str]]]:
    result: dict[str, dict[str, list[str]]] = {}
    for doc in docs or []:
        result[doc.doc_id] = _tokenize_unique(result, doc, taxonomy, use_stemmer)
    return result


def _tokenize_unique(
    seen: Mapping[str, Any],
    doc: ProcedureDoc,
    taxonomy: Mapping[str, DocTaxonomyItem] | None,
    use_stemmer: bool,
) -> dict[str, list[str]]:
    if doc.doc_id in seen:
        raise ValueError(f"Duplicate doc_id in corpus: {doc.doc_id!r}")
    return tokenize_document(doc, taxonomy, use_stemmer)


def _plain(obj: Any) -> Any:
    to_dict = getattr(obj, "to_dict", None)
    return to_dict() if callable(to_dict) else obj


def corpus_fingerprint(
    docs: list[ProcedureDoc],
    taxonomy: Mapping[str, DocTaxonomyItem] | None,
    use_stemmer: bool = True,
) -> str:
    """Stable SHA-256 of everything the index content depends on.

    Store it with the cache (``index.fingerprint``) and compare on startup so an
    edited corpus never serves a stale ``index_cache.json``.  Changes to the
    dictionaries / preprocessing code are *not* covered: delete the cache then.
    """
    taxonomy = taxonomy or {}
    payload = {
        "format_version": INDEX_FORMAT_VERSION,
        "use_stemmer": bool(use_stemmer),
        "field_boosts": DEFAULT_FIELD_BOOSTS,
        "docs": [_plain(d) for d in sorted(docs or [], key=lambda d: d.doc_id)],
        "taxonomy": [_plain(taxonomy[k]) for k in sorted(taxonomy)],
    }
    blob = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# The index
# --------------------------------------------------------------------------- #
class InvertedIndex:
    """Immutable-by-convention positional inverted index.

    Satisfies :class:`core.models.InvertedIndexProtocol`.  Construct through
    :func:`build_index`, :meth:`from_field_tokens` or :func:`load_index`.
    """

    def __init__(
        self,
        *,
        postings: Mapping[str, list[Posting]],
        field_lengths: Mapping[str, Mapping[str, int]],
        use_stemmer: bool = True,
        field_boosts: Mapping[str, float] | None = None,
        fingerprint: str = "",
    ) -> None:
        self.use_stemmer: bool = bool(use_stemmer)
        self.field_boosts: dict[str, float] = dict(
            DEFAULT_FIELD_BOOSTS if field_boosts is None else field_boosts
        )
        self.fingerprint: str = str(fingerprint or "")

        extra = {f for lens in field_lengths.values() for f in lens if f not in FIELD_ORDER}
        self._fields: tuple[str, ...] = tuple(FIELD_ORDER) + tuple(sorted(extra))
        self._doc_ids: list[str] = sorted(field_lengths)
        self._field_lengths: dict[str, dict[str, int]] = {
            d: {f: int(field_lengths[d].get(f, 0)) for f in self._fields}
            for d in self._doc_ids
        }

        self._postings: dict[str, list[Posting]] = {}
        for term in sorted(postings):
            plist = sorted(postings[term], key=lambda p: p.doc_id)
            if not plist:
                continue
            self._validate_postings(term, plist)
            self._postings[term] = plist

        n = len(self._doc_ids)
        weight = self._weight

        # D2: dl_w(d) = sum(W_f * len_f(d)), avgdl_w = mean(dl_w)
        self._doc_length: dict[str, float] = {
            d: sum(weight(f) * self._field_lengths[d][f] for f in self._fields)
            for d in self._doc_ids
        }
        avg_doc_length = sum(self._doc_length.values()) / n if n else 0.0
        field_avg = {
            f: (sum(self._field_lengths[d][f] for d in self._doc_ids) / n if n else 0.0)
            for f in self._fields
        }

        # D5: idf = log10(N/df), 0.0 when df == 0 (or N == 0); df == N -> 0.0
        df_table = {t: len(pl) for t, pl in self._postings.items()}
        idf_table = {
            t: (math.log10(n / df) if df > 0 and n > 0 else 0.0) for t, df in df_table.items()
        }

        # tf_w, doc weights, norms -- all precomputed.
        self._weighted_tf: dict[str, dict[str, float]] = {}
        self._vectors: dict[str, dict[str, float]] = {d: {} for d in self._doc_ids}
        self._vectors_idf: dict[str, dict[str, float]] = {d: {} for d in self._doc_ids}
        for term, plist in self._postings.items():
            per_doc: dict[str, float] = {}
            for posting in plist:
                tf_w = sum(weight(f) * c for f, c in posting.field_tfs.items())
                per_doc[posting.doc_id] = tf_w
                if tf_w > 0.0:
                    w = 1.0 + math.log10(tf_w)
                    self._vectors[posting.doc_id][term] = w
                    self._vectors_idf[posting.doc_id][term] = w * idf_table[term]
            self._weighted_tf[term] = per_doc
        self._doc_norm: dict[str, float] = {
            d: math.sqrt(sum(w * w for w in vec.values())) for d, vec in self._vectors.items()
        }

        self.stats: IndexStats = IndexStats(
            num_docs=n,
            vocab_size=len(self._postings),
            avg_doc_length=avg_doc_length,
            field_avg_lengths=field_avg,
            df_table=df_table,
            idf_table=idf_table,
        )

    # -- construction helpers ------------------------------------------------ #
    @classmethod
    def from_field_tokens(
        cls,
        field_tokens: Mapping[str, Mapping[str, list[str]]],
        *,
        use_stemmer: bool = True,
        field_boosts: Mapping[str, float] | None = None,
        fingerprint: str = "",
    ) -> InvertedIndex:
        """Build from ``{doc_id: {field: [tokens]}}`` (token index = position)."""
        accumulator: dict[str, dict[str, tuple[dict[str, int], list[int]]]] = {}
        field_lengths: dict[str, dict[str, int]] = {}
        for doc_id in sorted(field_tokens):
            fields = field_tokens[doc_id]
            lengths: dict[str, int] = {}
            names = [f for f in FIELD_ORDER if f in fields] + sorted(
                f for f in fields if f not in FIELD_ORDER
            )
            for field_name in names:
                tokens = [t for t in fields[field_name] if t]
                lengths[field_name] = len(tokens)
                for position, token in enumerate(tokens):
                    per_doc = accumulator.setdefault(token, {})
                    field_tfs, positions = per_doc.setdefault(doc_id, ({}, []))
                    field_tfs[field_name] = field_tfs.get(field_name, 0) + 1
                    positions.append(position)
            field_lengths[doc_id] = lengths

        postings = {
            term: [
                Posting(
                    doc_id=doc_id,
                    tf=sum(field_tfs.values()),
                    field_tfs=dict(field_tfs),
                    positions=list(positions),
                )
                for doc_id, (field_tfs, positions) in per_doc.items()
            ]
            for term, per_doc in accumulator.items()
        }
        return cls(
            postings=postings,
            field_lengths=field_lengths,
            use_stemmer=use_stemmer,
            field_boosts=field_boosts,
            fingerprint=fingerprint,
        )

    @staticmethod
    def _validate_postings(term: str, plist: list[Posting]) -> None:
        previous: str | None = None
        for posting in plist:
            if posting.doc_id == previous:
                raise ValueError(f"Duplicate posting for term {term!r}, doc {posting.doc_id!r}")
            previous = posting.doc_id
            if not posting.tf == sum(posting.field_tfs.values()) == len(posting.positions):
                raise ValueError(
                    f"Posting invariant tf == sum(field_tfs) == len(positions) "
                    f"violated for term {term!r}, doc {posting.doc_id!r}"
                )

    def _weight(self, field_name: str) -> float:
        return self.field_boosts.get(field_name, 1.0)

    # -- InvertedIndexProtocol ------------------------------------------------ #
    def vocabulary(self) -> set[str]:
        return set(self._postings)

    def all_doc_ids(self) -> list[str]:
        return list(self._doc_ids)

    def postings(self, term: str) -> list[Posting]:
        return list(self._postings.get(term, ()))

    def df(self, term: str) -> int:
        return len(self._postings.get(term, ()))

    def idf(self, term: str) -> float:
        return self.stats.idf_table.get(term, 0.0)

    def weighted_tf(self, term: str, doc_id: str) -> float:
        return self._weighted_tf.get(term, {}).get(doc_id, 0.0)

    def doc_length(self, doc_id: str) -> float:
        """Weighted document length ``dl_w``."""
        return self._doc_length.get(doc_id, 0.0)

    def doc_norm(self, doc_id: str) -> float:
        """L2 norm of the no-idf vector ``w(t,d) = 1 + log10(tf_w)``."""
        return self._doc_norm.get(doc_id, 0.0)

    def doc_vector(self, doc_id: str, *, with_idf: bool = False) -> dict[str, float]:
        source = self._vectors_idf if with_idf else self._vectors
        return dict(source.get(doc_id, {}))

    # -- extras --------------------------------------------------------------- #
    def field_length(self, doc_id: str, field_name: str) -> int:
        """Raw (un-boosted) token count of one field of one document."""
        return self._field_lengths.get(doc_id, {}).get(field_name, 0)

    # -- (de)serialisation ---------------------------------------------------- #
    def to_payload(self) -> dict[str, Any]:
        return {
            "format_version": INDEX_FORMAT_VERSION,
            "use_stemmer": self.use_stemmer,
            "field_boosts": dict(self.field_boosts),
            "fingerprint": self.fingerprint,
            "doc_ids": list(self._doc_ids),
            "field_lengths": {d: dict(v) for d, v in self._field_lengths.items()},
            "postings": {
                term: [
                    [p.doc_id, p.tf, dict(p.field_tfs), list(p.positions)] for p in plist
                ]
                for term, plist in self._postings.items()
            },
        }

    @classmethod
    def from_payload(cls, payload: Any) -> InvertedIndex:
        if not isinstance(payload, dict):
            raise ValueError("Index payload must be a JSON object")
        version = payload.get("format_version")
        if version != INDEX_FORMAT_VERSION:
            raise ValueError(
                f"Unsupported index format_version {version!r} (expected {INDEX_FORMAT_VERSION})"
            )
        field_lengths = {
            str(d): {str(f): int(n) for f, n in lens.items()}
            for d, lens in payload["field_lengths"].items()
        }
        if set(payload["doc_ids"]) != set(field_lengths):
            raise ValueError("Index payload doc_ids and field_lengths disagree")
        postings: dict[str, list[Posting]] = {}
        for term, rows in payload["postings"].items():
            plist: list[Posting] = []
            for row in rows:
                doc_id, tf, field_tfs, positions = row
                if doc_id not in field_lengths:
                    raise ValueError(f"Posting references unknown doc_id {doc_id!r}")
                plist.append(
                    Posting(
                        doc_id=str(doc_id),
                        tf=int(tf),
                        field_tfs={str(f): int(c) for f, c in field_tfs.items()},
                        positions=[int(p) for p in positions],
                    )
                )
            postings[str(term)] = plist
        return cls(
            postings=postings,
            field_lengths=field_lengths,
            use_stemmer=bool(payload["use_stemmer"]),
            field_boosts={str(f): float(w) for f, w in payload["field_boosts"].items()},
            fingerprint=str(payload.get("fingerprint", "")),
        )


# --------------------------------------------------------------------------- #
# Build / trace
# --------------------------------------------------------------------------- #
def build_index(
    docs: list[ProcedureDoc],
    taxonomy: dict[str, DocTaxonomyItem],
    use_stemmer: bool = True,
) -> InvertedIndex:
    """Build the index for ``docs`` (empty corpus -> valid empty index)."""
    field_tokens = _tokenize_corpus(docs, taxonomy, use_stemmer)
    return InvertedIndex.from_field_tokens(
        field_tokens,
        use_stemmer=use_stemmer,
        fingerprint=corpus_fingerprint(docs, taxonomy, use_stemmer),
    )


def trace_build_index(
    docs: list[ProcedureDoc],
    taxonomy: dict[str, DocTaxonomyItem],
    use_stemmer: bool = True,
) -> Iterator[TraceStep]:
    """Step-by-step view of :func:`build_index` (same result, same code path)."""
    counter = itertools.count()

    def step(stage: str, description: str, payload: dict[str, Any]) -> TraceStep:
        return TraceStep(
            step_index=next(counter), stage=stage, description=description, payload=payload
        )

    docs = list(docs or [])
    yield step(
        "start",
        f"Indexing {len(docs)} procedure(s) (stemmer {'on' if use_stemmer else 'off'}).",
        {
            "num_docs": len(docs),
            "use_stemmer": bool(use_stemmer),
            "field_boosts": dict(DEFAULT_FIELD_BOOSTS),
        },
    )

    field_tokens: dict[str, dict[str, list[str]]] = {}
    for doc in docs:
        tokens = _tokenize_unique(field_tokens, doc, taxonomy, use_stemmer)
        field_tokens[doc.doc_id] = tokens
        lengths = {f: len(tokens[f]) for f in FIELD_ORDER}
        yield step(
            "tokenize_document",
            f"Tokenised {doc.doc_id}: {sum(lengths.values())} tokens across {len(FIELD_ORDER)} fields.",
            {
                "doc_id": doc.doc_id,
                "field_lengths": lengths,
                "weighted_length": sum(DEFAULT_FIELD_BOOSTS[f] * lengths[f] for f in FIELD_ORDER),
                "sample_tokens": {f: tokens[f][:5] for f in FIELD_ORDER},
            },
        )

    index = InvertedIndex.from_field_tokens(
        field_tokens,
        use_stemmer=use_stemmer,
        fingerprint=corpus_fingerprint(docs, taxonomy, use_stemmer),
    )
    stats = index.stats

    top_terms = sorted(stats.df_table.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
    yield step(
        "build_postings",
        f"Built postings for {stats.vocab_size} distinct term(s).",
        {
            "vocab_size": stats.vocab_size,
            "total_postings": sum(stats.df_table.values()),
            "top_terms_by_df": [{"term": t, "df": df} for t, df in top_terms],
        },
    )
    yield step(
        "collection_statistics",
        f"N = {stats.num_docs}, weighted average document length = {stats.avg_doc_length:.4f}.",
        {
            "num_docs": stats.num_docs,
            "avg_doc_length": stats.avg_doc_length,
            "field_avg_lengths": dict(stats.field_avg_lengths),
        },
    )
    top_idf = sorted(stats.idf_table.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
    yield step(
        "idf_table",
        "idf(t) = log10(N / df) for every term (0.0 when df == N).",
        {"top_idf": [{"term": t, "idf": v} for t, v in top_idf]},
    )
    yield step(
        "document_vectors",
        "Precomputed w(t,d) = 1 + log10(tf_w) vectors and their L2 norms.",
        {
            "doc_norms": {d: index.doc_norm(d) for d in index.all_doc_ids()},
            "doc_lengths": {d: index.doc_length(d) for d in index.all_doc_ids()},
        },
    )
    yield step(
        "done",
        "Index ready.",
        {
            "num_docs": stats.num_docs,
            "vocab_size": stats.vocab_size,
            "avg_doc_length": stats.avg_doc_length,
            "fingerprint": index.fingerprint,
        },
    )


# --------------------------------------------------------------------------- #
# Persistence (UTF-8, ensure_ascii=False, atomic write)
# --------------------------------------------------------------------------- #
def default_index_cache_path() -> Path:
    """``index_cache.json`` inside :func:`core.paths.get_user_data_dir`."""
    return user_data_path(INDEX_CACHE_FILENAME)


def save_index(index: InvertedIndex, path: Path) -> None:
    """Write ``index`` to ``path`` as UTF-8 JSON (no BOM, no ``\\uXXXX`` escapes).

    The file is written to a sibling temp file and moved into place with
    :func:`os.replace`, so a crash never leaves a half-written cache.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(index.to_payload(), ensure_ascii=False, separators=(",", ":"))
    temp_path = path.with_name(path.name + ".tmp")
    try:
        temp_path.write_text(text, encoding="utf-8")
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def load_index(path: Path) -> InvertedIndex:
    """Load an index saved by :func:`save_index`.

    Raises ``FileNotFoundError`` if the file is missing and ``ValueError`` if it is
    unreadable, malformed, of another format version, or violates the D9 posting
    invariant -- callers should treat both as "rebuild the index".
    """
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    try:
        return InvertedIndex.from_payload(json.loads(text))
    except (KeyError, TypeError, AttributeError, IndexError) as exc:
        raise ValueError(f"Corrupt index file {path}: {exc!r}") from exc