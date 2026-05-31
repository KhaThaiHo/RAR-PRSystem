"""Create encoder from config."""

from __future__ import annotations

from pathlib import Path


def create_encoder(cfg: dict, vectorizer_path=None):
    backend = cfg.get("backend", "specter2")
    if backend == "tfidf":
        import joblib

        from src.encoders.tfidf_encoder import TfidfEncoder

        enc = TfidfEncoder(
            max_features=cfg.get("tfidf_max_features", 8192),
            batch_size=cfg.get("batch_size", 16),
            fit_sample_size=cfg.get("fit_sample_size", 100_000),
        )
        if vectorizer_path and Path(vectorizer_path).exists():
            enc._vectorizer = joblib.load(vectorizer_path)
            enc._fitted = True
        return enc
    from src.encoders.manuscript_encoder import ManuscriptEncoder

    enc = ManuscriptEncoder(
        model_name=cfg.get("model_name", "allenai/specter2_base"),
        batch_size=cfg.get("batch_size", 16),
        device=cfg.get("device"),
    )
    if cfg.get("max_length"):
        enc.model.max_seq_length = int(cfg["max_length"])
    return enc
