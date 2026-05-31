"""Create ranker from config, with LightGBM -> sklearn fallback."""

from __future__ import annotations


def create_ranker(cfg: dict):
    backend = cfg.get("backend", "lightgbm")
    if backend == "sklearn":
        from src.ranker.sklearn_ranker import SklearnRanker

        return SklearnRanker(
            max_iter=cfg.get("n_estimators", 200),
            learning_rate=cfg.get("learning_rate", 0.05),
        )
    try:
        from src.ranker.lambdamart import LambdaMARTRanker

        return LambdaMARTRanker(
            num_leaves=cfg.get("num_leaves", 31),
            learning_rate=cfg.get("learning_rate", 0.05),
            n_estimators=cfg.get("n_estimators", 200),
            eval_at=cfg.get("eval_at", [1, 5, 10]),
        )
    except OSError:
        from src.ranker.sklearn_ranker import SklearnRanker

        print("LightGBM unavailable (libomp). Falling back to sklearn ranker.")
        return SklearnRanker(
            max_iter=cfg.get("n_estimators", 200),
            learning_rate=cfg.get("learning_rate", 0.05),
        )
