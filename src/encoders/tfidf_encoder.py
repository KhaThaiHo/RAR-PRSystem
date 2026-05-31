"""Lightweight TF-IDF encoder with chunked fit/transform for large corpora."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import joblib
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


class TfidfEncoder:
    def __init__(
        self,
        max_features: int = 8192,
        batch_size: int = 16,
        fit_sample_size: int = 100_000,
    ):
        self.batch_size = batch_size
        self.fit_sample_size = fit_sample_size
        self.max_features = max_features
        self.device = "cpu"  # TF-IDF is always CPU (sklearn)
        self._vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2))
        self._fitted = False

    def fit_on_text_chunks(self, text_chunks: Iterator[list[str]]) -> None:
        """Fit vocabulary on a sample of texts (first chunks up to fit_sample_size)."""
        sample: list[str] = []
        for texts in text_chunks:
            for t in texts:
                sample.append(t)
                if len(sample) >= self.fit_sample_size:
                    break
            if len(sample) >= self.fit_sample_size:
                break
        if not sample:
            raise ValueError("No texts to fit TF-IDF vectorizer.")
        self._vectorizer.fit(sample)
        self._fitted = True
        print(f"[encoder] TF-IDF max_features={self.max_features} device=cpu")

    def transform(self, texts: list[str]) -> sparse.csr_matrix:
        if not self._fitted:
            raise RuntimeError("Call fit_on_text_chunks before transform.")
        return self._vectorizer.transform(texts)

    def encode_sparse(self, texts: list[str]) -> sparse.csr_matrix:
        return normalize(self.transform(texts), norm="l2")

    def encode_dense_batch(self, texts: list[str]) -> np.ndarray:
        """Dense embedding for a small batch only."""
        return self.encode_sparse(texts).astype(np.float32).toarray()

    def fit_encode(self, texts: list[str]) -> np.ndarray:
        self._vectorizer.fit(texts)
        self._fitted = True
        return self.encode_dense_batch(texts)

    def encode(self, texts: list[str], normalize_emb: bool = True) -> np.ndarray:
        if not self._fitted:
            return self.fit_encode(texts)
        return self.encode_dense_batch(texts)

    def write_memmap_rows(
        self,
        text_chunks: Iterator[list[str]],
        out_path: Path,
        dim: int,
        total_rows: int,
        batch_rows: int = 2000,
    ) -> np.memmap:
        """Transform chunks and append rows to a memory-mapped float32 matrix."""
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        mmap = np.memmap(out_path, dtype=np.float32, mode="w+", shape=(total_rows, dim))
        offset = 0
        for texts in text_chunks:
            sparse_batch = self.encode_sparse(texts)
            for start in range(0, sparse_batch.shape[0], batch_rows):
                end = min(start + batch_rows, sparse_batch.shape[0])
                dense = sparse_batch[start:end].toarray().astype(np.float32)
                mmap[offset : offset + dense.shape[0]] = dense
                offset += dense.shape[0]
        mmap.flush()
        return mmap

    def save(self, path: Path) -> None:
        joblib.dump(self._vectorizer, path)

    def load(self, path: Path) -> None:
        self._vectorizer = joblib.load(path)
        self._fitted = True
