"""Learning-to-rank with LightGBM LambdaMART."""

from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np


class LambdaMARTRanker:
    def __init__(
        self,
        num_leaves: int = 31,
        learning_rate: float = 0.05,
        n_estimators: int = 200,
        eval_at: list[int] | None = None,
    ):
        self.eval_at = eval_at or [1, 5, 10]
        self.params = {
            "objective": "lambdarank",
            "metric": "ndcg",
            "eval_at": self.eval_at,
            "num_leaves": num_leaves,
            "learning_rate": learning_rate,
            "verbose": -1,
            "force_col_wise": True,
        }
        self.n_estimators = n_estimators
        self.model: lgb.Booster | None = None
        self.feature_names: list[str] = []

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        group: list[int],
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        group_val: list[int] | None = None,
        feature_names: list[str] | None = None,
    ):
        self.feature_names = feature_names or []
        train_set = lgb.Dataset(X, label=y, group=group, feature_name=self.feature_names)
        valid_sets = [train_set]
        valid_names = ["train"]
        if X_val is not None and y_val is not None and group_val is not None:
            valid_sets.append(lgb.Dataset(X_val, label=y_val, group=group_val, reference=train_set))
            valid_names.append("val")

        self.model = lgb.train(
            self.params,
            train_set,
            num_boost_round=self.n_estimators,
            valid_sets=valid_sets,
            valid_names=valid_names,
        )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model not trained.")
        return self.model.predict(X)

    def save(self, model_path: str | Path, feature_names_path: str | Path | None = None):
        if self.model is None:
            raise RuntimeError("Model not trained.")
        model_path = Path(model_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save_model(str(model_path))
        if feature_names_path:
            Path(feature_names_path).write_text(json.dumps(self.feature_names, indent=2))

    def load(self, model_path: str | Path, feature_names_path: str | Path | None = None):
        self.model = lgb.Booster(model_file=str(model_path))
        if feature_names_path and Path(feature_names_path).exists():
            self.feature_names = json.loads(Path(feature_names_path).read_text())
