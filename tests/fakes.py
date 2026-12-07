"""In-memory fake inverted index implementing InvertedIndexProtocol (Issue #21)."""

from __future__ import annotations

import math
from collections import defaultdict

from core.models import IndexStats, Posting

DEFAULT_FIELD_BOOSTS: dict[str, float] = {
    "title": 3.0,
    "required_docs": 2.5,
    "authority": 2.0,
    "steps": 1.0,
    "fees_and_time": 1.0,
    "legal_basis": 1.0,
}


class FakeInvertedIndex:
    """In-memory test double satisfying InvertedIndexProtocol with exact D1/D2 math."""

    def __init__(
        self,
        tokenized_docs: dict[str, dict[str, list[str]]],
        *,
        use_stemmer: bool = True,
        field_boosts: dict[str, float] | None = None,
    ) -> None:
        self.use_stemmer = use_stemmer
        self.field_boosts = dict(field_boosts or DEFAULT_FIELD_BOOSTS)

        self._doc_ids: list[str] = sorted(tokenized_docs.keys())
        self._postings: dict[str, list[Posting]] = defaultdict(list)
        self._weighted_tfs: dict[str, dict[str, float]] = defaultdict(dict)
        self._doc_lengths: dict[str, float] = {}
        self._doc_norms: dict[str, float] = {}
        self._doc_vectors_no_idf: dict[str, dict[str, float]] = {}

        field_lengths_sum: dict[str, float] = defaultdict(float)

        for doc_id in self._doc_ids:
            fields = tokenized_docs[doc_id]
            term_field_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
            term_positions: dict[str, list[int]] = defaultdict(list)

            weighted_len = 0.0
            pos_cursor = 0

            for field_name, tokens in fields.items():
                boost = self.field_boosts.get(field_name, 1.0)
                weighted_len += boost * len(tokens)
                field_lengths_sum[field_name] += len(tokens)

                for tok in tokens:
                    term_field_counts[tok][field_name] += 1
                    term_positions[tok].append(pos_cursor)
                    pos_cursor += 1

            self._doc_lengths[doc_id] = weighted_len

            vec_no_idf: dict[str, float] = {}
            norm_sq = 0.0

            for term in sorted(term_field_counts.keys()):
                f_counts = dict(term_field_counts[term])
                raw_tf = sum(f_counts.values())
                w_tf = sum(
                    self.field_boosts.get(f, 1.0) * cnt for f, cnt in f_counts.items()
                )
                self._weighted_tfs[term][doc_id] = w_tf

                posting = Posting(
                    doc_id=doc_id,
                    tf=raw_tf,
                    field_tfs=f_counts,
                    positions=term_positions[term],
                )
                self._postings[term].append(posting)

                weight = (1.0 + math.log10(w_tf)) if w_tf > 0.0 else 0.0
                vec_no_idf[term] = weight
                norm_sq += weight * weight

            self._doc_vectors_no_idf[doc_id] = vec_no_idf
            self._doc_norms[doc_id] = math.sqrt(norm_sq)

        num_docs = len(self._doc_ids)
        df_table = {term: len(plist) for term, plist in self._postings.items()}
        idf_table = {
            term: (math.log10(num_docs / df_val) if (num_docs > 0 and df_val > 0) else 0.0)
            for term, df_val in df_table.items()
        }
        avg_doc_length = (
            sum(self._doc_lengths.values()) / num_docs if num_docs > 0 else 0.0
        )
        field_avg_lengths = {
            f: (total / num_docs if num_docs > 0 else 0.0)
            for f, total in field_lengths_sum.items()
        }

        self.stats = IndexStats(
            num_docs=num_docs,
            vocab_size=len(self._postings),
            avg_doc_length=avg_doc_length,
            field_avg_lengths=field_avg_lengths,
            df_table=df_table,
            idf_table=idf_table,
        )

    @classmethod
    def from_tokens(
        cls,
        tokenized_docs: dict[str, dict[str, list[str]]],
        *,
        use_stemmer: bool = True,
        field_boosts: dict[str, float] | None = None,
    ) -> FakeInvertedIndex:
        return cls(tokenized_docs, use_stemmer=use_stemmer, field_boosts=field_boosts)

    def vocabulary(self) -> set[str]:
        return set(self._postings.keys())

    def all_doc_ids(self) -> list[str]:
        return list(self._doc_ids)

    def postings(self, term: str) -> list[Posting]:
        return list(self._postings.get(term, []))

    def df(self, term: str) -> int:
        return self.stats.df_table.get(term, 0)

    def idf(self, term: str) -> float:
        return self.stats.idf_table.get(term, 0.0)

    def weighted_tf(self, term: str, doc_id: str) -> float:
        return self._weighted_tfs.get(term, {}).get(doc_id, 0.0)

    def doc_length(self, doc_id: str) -> float:
        return self._doc_lengths.get(doc_id, 0.0)

    def doc_norm(self, doc_id: str) -> float:
        return self._doc_norms.get(doc_id, 0.0)

    def doc_vector(self, doc_id: str, *, with_idf: bool = False) -> dict[str, float]:
        base = self._doc_vectors_no_idf.get(doc_id, {})
        if not with_idf:
            return dict(base)
        return {term: w * self.idf(term) for term, w in base.items()}
