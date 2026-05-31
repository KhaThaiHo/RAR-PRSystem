"""Build (query, journal) feature matrix for LambdaMART training."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
from tqdm import tqdm

from src.data.dataset import Manuscript, iter_manuscript_chunks, load_manuscripts
from src.features.pair_features import build_pair_features
from src.retrieval.hybrid import HybridRetriever


def build_ranking_dataset(
    manuscripts: list[Manuscript],
    query_embeddings: np.ndarray,
    retriever: HybridRetriever,
    journals: dict,
    paper_embeddings: np.ndarray,
    paper_journal_labels: np.ndarray,
    journal_embeddings: np.ndarray,
    journal_ids: np.ndarray,
    negative_sample_ratio: int = 5,
    min_candidates: int = 50,
    top_k: int = 5,
    recency_decay: float = 0.95,
    exclude_self: bool = True,
    max_queries: int | None = None,
    show_progress: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    journal_id_to_index = {int(jid): i for i, jid in enumerate(journal_ids)}
    all_journal_ids = list(journals.keys())

    X_rows: list[np.ndarray] = []
    y_rows: list[int] = []
    groups: list[int] = []

    scope_v = retriever._scope_vectorizer
    scope_m = retriever._scope_matrix
    cat_v = retriever._cat_vectorizer
    cat_m = retriever._cat_matrix

    pairs = list(zip(manuscripts, query_embeddings))
    if max_queries is not None:
        pairs = pairs[:max_queries]

    iterator = tqdm(pairs, desc="Building ranking features") if show_progress else pairs

    for i, (ms, q_emb) in enumerate(iterator):
        if ms.label is None:
            continue

        retrieval = retriever.retrieve(
            q_emb,
            ms,
            exclude_paper_idx=i if exclude_self else None,
        )
        candidates = set(retrieval.candidates)
        candidates.add(ms.label)

        if len(candidates) < min_candidates:
            extra = set(all_journal_ids) - candidates
            need = min_candidates - len(candidates)
            candidates.update(random.sample(list(extra), min(len(extra), need)))

        positives = {ms.label}
        negatives = list(candidates - positives)
        max_neg = negative_sample_ratio * len(positives)
        if len(negatives) > max_neg:
            negatives = random.sample(negatives, max_neg)

        pair_journals = list(positives) + negatives
        random.shuffle(pair_journals)

        for jid in pair_journals:
            feats = build_pair_features(
                manuscript=ms,
                journal_id=jid,
                query_embedding=q_emb,
                paper_embeddings=paper_embeddings,
                paper_journal_labels=paper_journal_labels,
                journal_embeddings=journal_embeddings,
                journal_id_to_index=journal_id_to_index,
                journals=journals,
                retrieval=retrieval,
                scope_vectorizer=scope_v,
                scope_matrix=scope_m,
                cat_vectorizer=cat_v,
                cat_matrix=cat_m,
                journal_ids=journal_ids,
                top_k=top_k,
                recency_decay=recency_decay,
                exclude_paper_idx=i if exclude_self else None,
                retrieved_paper_indices=retrieval.paper_indices,
                retrieved_paper_sims=retrieval.paper_sims,
            )
            X_rows.append(feats)
            y_rows.append(1 if jid == ms.label else 0)

        groups.append(len(pair_journals))

    return np.vstack(X_rows), np.array(y_rows, dtype=np.float32), groups


def load_split_with_embeddings(
    split_path: str | Path,
    encoder,
    max_rows: int | None = None,
    csv_chunksize: int = 10_000,
    encode_batch_rows: int = 2000,
) -> tuple[list[Manuscript], np.ndarray]:
    """Load split and encode in chunks (avoid OOM on large CSV)."""
    if max_rows is not None:
        manuscripts = load_manuscripts(split_path, max_rows=max_rows)
        if hasattr(encoder, "encode_sparse"):
            emb_chunks = []
            texts = [m.text() for m in manuscripts]
            for s in range(0, len(texts), encode_batch_rows):
                emb_chunks.append(encoder.encode_dense_batch(texts[s : s + encode_batch_rows]))
            return manuscripts, np.vstack(emb_chunks)
        return manuscripts, encoder.encode([m.text() for m in manuscripts])

    manuscripts: list[Manuscript] = []
    emb_chunks: list[np.ndarray] = []
    for ms_chunk, texts in iter_manuscript_chunks(split_path, csv_chunksize):
        manuscripts.extend(ms_chunk)
        if hasattr(encoder, "encode_sparse"):
            for s in range(0, len(texts), encode_batch_rows):
                emb_chunks.append(encoder.encode_dense_batch(texts[s : s + encode_batch_rows]))
        else:
            emb_chunks.append(encoder.encode(texts))

    return manuscripts, np.vstack(emb_chunks)
