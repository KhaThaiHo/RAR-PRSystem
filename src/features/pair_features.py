"""Feature construction per (paper, journal) pair."""

from __future__ import annotations

import re

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from src.data.dataset import Journal, Manuscript
from src.retrieval.hybrid import RetrievalResult

FEATURE_NAMES = [
    "max_paper_sim",
    "mean_paper_sim",
    "topk_mean_paper_sim",
    "paper_evidence_count",
    "recency_weighted_sim",
    "prototype_distance",
    "scope_similarity",
    "category_match",
    "keyword_overlap",
    "in_from_papers",
    "in_from_prototypes",
    "in_from_scope",
    "in_from_category",
]


def _keyword_overlap(ms: Manuscript, journal: Journal) -> float:
    def tokens(s: str) -> set[str]:
        return {t.lower() for t in re.findall(r"[a-zA-Z]{3,}", s)}

    ms_kw = tokens(ms.keywords) | tokens(ms.title)
    j_kw = tokens(journal.name) | tokens(journal.aims)
    for c in journal.categories:
        j_kw |= tokens(c)
    if not ms_kw or not j_kw:
        return 0.0
    return len(ms_kw & j_kw) / len(ms_kw | j_kw)


def build_pair_features(
    manuscript: Manuscript,
    journal_id: int,
    query_embedding: np.ndarray,
    paper_embeddings: np.ndarray,
    paper_journal_labels: np.ndarray,
    journal_embeddings: np.ndarray,
    journal_id_to_index: dict[int, int],
    journals: dict[int, Journal],
    retrieval: RetrievalResult,
    scope_vectorizer,
    scope_matrix,
    cat_vectorizer,
    cat_matrix,
    journal_ids: np.ndarray,
    top_k: int = 5,
    recency_decay: float = 0.95,
    exclude_paper_idx: int | None = None,
    retrieved_paper_indices: np.ndarray | None = None,
    retrieved_paper_sims: np.ndarray | None = None,
) -> np.ndarray:
    q = query_embedding.reshape(1, -1)
    j_idx = journal_id_to_index.get(journal_id)
    journal = journals[journal_id]

    # Paper sims: from top-N retrieved papers (scalable) or full corpus mask (small data)
    if retrieved_paper_indices is not None and len(retrieved_paper_indices) > 0:
        mask_j = paper_journal_labels[retrieved_paper_indices] == journal_id
        paper_sims = retrieved_paper_sims[mask_j] if retrieved_paper_sims is not None else np.array([])
    else:
        mask = paper_journal_labels == journal_id
        if exclude_paper_idx is not None:
            idx_arr = np.arange(len(paper_journal_labels))
            mask = mask & (idx_arr != exclude_paper_idx)
        paper_sims = (q @ paper_embeddings[mask].T).flatten() if mask.any() else np.array([])

    if len(paper_sims) > 0:
        sorted_sims = np.sort(paper_sims)[::-1]
        max_sim = float(sorted_sims[0])
        mean_sim = float(sorted_sims.mean())
        topk_mean = float(sorted_sims[:top_k].mean())
        evidence = float(len(sorted_sims))
        weights = recency_decay ** np.arange(len(sorted_sims))
        recency_sim = float(np.average(sorted_sims, weights=weights))
    else:
        max_sim = mean_sim = topk_mean = evidence = recency_sim = 0.0

    # Prototype distance (cosine sim -> distance)
    if j_idx is not None:
        proto_sim = float((q @ journal_embeddings[j_idx : j_idx + 1].T).flatten()[0])
        proto_dist = 1.0 - proto_sim
    else:
        proto_dist = 1.0

    # Scope similarity
    scope_q = scope_vectorizer.transform([manuscript.text()])
    scope_row = scope_matrix[j_idx : j_idx + 1] if j_idx is not None else scope_matrix[:0]
    scope_sim = (
        float(cosine_similarity(scope_q, scope_row).flatten()[0])
        if j_idx is not None
        else 0.0
    )

    # Category match
    kw = manuscript.keywords.replace(";", " ").replace(",", " ")
    cat_q = cat_vectorizer.transform([kw or manuscript.text()])
    cat_row = cat_matrix[j_idx : j_idx + 1] if j_idx is not None else cat_matrix[:0]
    cat_sim = (
        float(cosine_similarity(cat_q, cat_row).flatten()[0])
        if j_idx is not None
        else 0.0
    )

    kw_overlap = _keyword_overlap(manuscript, journal)

    return np.array(
        [
            max_sim,
            mean_sim,
            topk_mean,
            evidence,
            recency_sim,
            proto_dist,
            scope_sim,
            cat_sim,
            kw_overlap,
            float(journal_id in retrieval.from_papers),
            float(journal_id in retrieval.from_prototypes),
            float(journal_id in retrieval.from_scope),
            float(journal_id in retrieval.from_category),
        ],
        dtype=np.float32,
    )
