"""Scientific text encoder for manuscripts and journal scope."""

from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer


def resolve_device(device: str | None) -> str:
    """Map config value to sentence-transformers device string."""
    if device is None or device == "auto":
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    return device


class ManuscriptEncoder:
    """Wraps SPECTER2 / SciBERT-style sentence encoders."""

    def __init__(
        self,
        model_name: str = "allenai/specter2_base",
        batch_size: int = 16,
        device: str | None = None,
    ):
        self.device = resolve_device(device)
        self.model = SentenceTransformer(model_name, device=self.device)
        self.batch_size = batch_size
        print(f"[encoder] SPECTER2 model={model_name} device={self.device}")

    def encode(self, texts: list[str], normalize: bool = True) -> np.ndarray:
        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=len(texts) > 32,
            convert_to_numpy=True,
        )
        if normalize:
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1, norms)
            embeddings = embeddings / norms
        return embeddings.astype(np.float32)
