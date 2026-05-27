"""Hybrid candidate journal retrieval: papers, prototypes, scope, category."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.data.dataset import Journal, Manuscript
from src.retrieval.paper_index import PaperIndex


@dataclass
class RetrievalResult:
    from_papers: set[int] = field(default_factory=set)
    from_prototypes: set[int] = field(default_factory=set)
    from_scope: set[int] = field(default_factory=set)
    from_category: set[int] = field(default_factory=set)
    # For scalable paper-sim features: top similar papers from last retrieve()
    paper_indices: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))
    paper_sims: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float32))

    @property
    def candidates(self) -> set[int]:
        return (
            self.from_papers
            | self.from_prototypes
            | self.from_scope
            | self.from_category
        )


class HybridRetriever:
    def __init__(
        self,
        paper_embeddings: np.ndarray,
        paper_journal_labels: np.ndarray,
        journal_embeddings: np.ndarray,
        journal_ids: np.ndarray,
        journals: dict[int, Journal],
        top_n_papers: int = 50,
        top_m_prototypes: int = 30,
        top_k_scope: int = 20,
        top_k_category: int = 20,
        search_chunk_size: int = 50_000,
    ):
        self.paper_index = PaperIndex(
            paper_embeddings, paper_journal_labels, search_chunk_size=search_chunk_size
        )
        self.paper_journal_labels = paper_journal_labels.astype(int)
        self.journal_embeddings = journal_embeddings
        self.journal_ids = journal_ids.astype(int)
        self.journals = journals
        self.top_n = top_n_papers
        self.top_m = top_m_prototypes
        self.top_k_scope = top_k_scope
        self.top_k_category = top_k_category

        scope_texts = [journals[int(jid)].scope_text() for jid in journal_ids]
        cat_texts = [" ".join(journals[int(jid)].categories) for jid in journal_ids]
        self._scope_vectorizer = TfidfVectorizer(max_features=8000, ngram_range=(1, 2))
        self._scope_matrix = self._scope_vectorizer.fit_transform(scope_texts)
        self._cat_vectorizer = TfidfVectorizer(max_features=4000)
        self._cat_matrix = self._cat_vectorizer.fit_transform(cat_texts)

    def retrieve(
        self,
        query_embedding: np.ndarray,
        manuscript: Manuscript,
        exclude_paper_idx: int | None = None,
    ) -> RetrievalResult:
        q = query_embedding.reshape(1, -1)
        result = RetrievalResult()

        idxs, sims = self.paper_index.search(q, self.top_n, exclude_idx=exclude_paper_idx)
        result.paper_indices = idxs
        result.paper_sims = sims
        for i in idxs:
            result.from_papers.add(int(self.paper_journal_labels[int(i)]))

        proto_sims = (q @ self.journal_embeddings.T).flatten()
        top_proto = np.argsort(-proto_sims)[: self.top_m]
        result.from_prototypes.update(int(self.journal_ids[i]) for i in top_proto)

        ms_text = manuscript.text()
        scope_q = self._scope_vectorizer.transform([ms_text])
        scope_sims = cosine_similarity(scope_q, self._scope_matrix).flatten()
        top_scope = np.argsort(-scope_sims)[: self.top_k_scope]
        result.from_scope.update(int(self.journal_ids[i]) for i in top_scope)

        kw = manuscript.keywords.replace(";", " ").replace(",", " ")
        cat_q = self._cat_vectorizer.transform([kw or ms_text])
        cat_sims = cosine_similarity(cat_q, self._cat_matrix).flatten()
        top_cat = np.argsort(-cat_sims)[: self.top_k_category]
        result.from_category.update(int(self.journal_ids[i]) for i in top_cat)

        return result
