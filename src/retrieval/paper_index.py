"""Memory-efficient similar-paper search over mmap embeddings."""

from __future__ import annotations

from pathlib import Path

import numpy as np


class PaperIndex:
    def __init__(
        self,
        embeddings: np.ndarray | np.memmap,
        labels: np.ndarray,
        search_chunk_size: int = 50_000,
    ):
        self.embeddings = embeddings
        self.labels = labels.astype(np.int32)
        self.search_chunk_size = search_chunk_size
        self.n_papers = int(embeddings.shape[0])
        self.dim = int(embeddings.shape[1])

    @classmethod
    def from_memmap(
        cls,
        emb_path: str | Path,
        labels: np.ndarray,
        dim: int,
        search_chunk_size: int = 50_000,
    ) -> "PaperIndex":
        emb = np.memmap(emb_path, dtype=np.float32, mode="r", shape=(len(labels), dim))
        return cls(emb, labels, search_chunk_size=search_chunk_size)

    def search(
        self,
        query: np.ndarray,
        top_n: int,
        exclude_idx: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        q = query.reshape(1, -1).astype(np.float32)
        best_idx = np.full(top_n, -1, dtype=np.int64)
        best_sim = np.full(top_n, -np.inf, dtype=np.float32)

        for start in range(0, self.n_papers, self.search_chunk_size):
            end = min(start + self.search_chunk_size, self.n_papers)
            chunk = np.asarray(self.embeddings[start:end], dtype=np.float32)
            sims = (q @ chunk.T).flatten()
            for local_i, sim in enumerate(sims):
                global_i = start + local_i
                if exclude_idx is not None and global_i == exclude_idx:
                    continue
                if sim <= best_sim[-1]:
                    continue
                pos = int(np.searchsorted(-best_sim, -sim))
                best_sim = np.insert(best_sim, pos, sim)[:top_n]
                best_idx = np.insert(best_idx, pos, global_i)[:top_n]

        valid = best_idx >= 0
        order = np.argsort(-best_sim[valid])
        return best_idx[valid][order], best_sim[valid][order]
