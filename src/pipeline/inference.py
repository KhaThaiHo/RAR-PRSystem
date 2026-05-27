"""Rerank candidate journals for a single query."""

from __future__ import annotations

import numpy as np

from src.features.pair_features import build_pair_features
from src.retrieval.hybrid import HybridRetriever
from typing import Protocol


class RankerModel(Protocol):
    def predict(self, X: np.ndarray) -> np.ndarray: ...


def rank_candidates_for_query(
    ms,
    q_emb: np.ndarray,
    retriever: HybridRetriever,
    ranker: RankerModel,
    journals: dict,
    paper_emb: np.ndarray,
    paper_labels: np.ndarray,
    journal_emb: np.ndarray,
    journal_ids: np.ndarray,
    journal_id_to_index: dict[int, int],
    top_k_final: int = 10,
    exclude_idx: int | None = None,
) -> list[int]:
    retrieval = retriever.retrieve(q_emb, ms, exclude_paper_idx=exclude_idx)
    candidates = list(retrieval.candidates)
    if ms.label is not None and ms.label not in candidates:
        candidates.append(ms.label)

    scope_v = retriever._scope_vectorizer
    scope_m = retriever._scope_matrix
    cat_v = retriever._cat_vectorizer
    cat_m = retriever._cat_matrix

    rows = []
    for jid in candidates:
        feats = build_pair_features(
            manuscript=ms,
            journal_id=jid,
            query_embedding=q_emb,
            paper_embeddings=paper_emb,
            paper_journal_labels=paper_labels,
            journal_embeddings=journal_emb,
            journal_id_to_index=journal_id_to_index,
            journals=journals,
            retrieval=retrieval,
            scope_vectorizer=scope_v,
            scope_matrix=scope_m,
            cat_vectorizer=cat_v,
            cat_matrix=cat_m,
            journal_ids=journal_ids,
            exclude_paper_idx=exclude_idx,
            retrieved_paper_indices=retrieval.paper_indices,
            retrieved_paper_sims=retrieval.paper_sims,
        )
        rows.append((jid, feats))

    X = np.vstack([r[1] for r in rows])
    scores = ranker.predict(X)
    order = np.argsort(-scores)
    return [rows[i][0] for i in order[:top_k_final]]
