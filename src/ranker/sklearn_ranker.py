"""Sklearn-based ranker fallback when LightGBM is unavailable."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier


class SklearnRanker:
    def __init__(self, max_iter: int = 200, learning_rate: float = 0.05):
        self.model = HistGradientBoostingClassifier(
            max_iter=max_iter,
            learning_rate=learning_rate,
            random_state=42,
        )
        self.feature_names: list[str] = []

    def fit(self, X, y, group, X_val=None, y_val=None, group_val=None, feature_names=None):
        self.feature_names = feature_names or []
        self.model.fit(X, y.astype(int))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        proba = self.model.predict_proba(X)
        if proba.shape[1] == 2:
            return proba[:, 1]
        return self.model.predict(X).astype(float)

    def save(self, model_path: str | Path, feature_names_path: str | Path | None = None):
        model_path = Path(model_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        with open(model_path.with_suffix(".pkl"), "wb") as f:
            pickle.dump(self.model, f)
        if feature_names_path:
            Path(feature_names_path).write_text(json.dumps(self.feature_names, indent=2))

    def load(self, model_path: str | Path, feature_names_path: str | Path | None = None):
        with open(Path(model_path).with_suffix(".pkl"), "rb") as f:
            self.model = pickle.load(f)
        if feature_names_path and Path(feature_names_path).exists():
            self.feature_names = json.loads(Path(feature_names_path).read_text())
