"""Ranking metrics: Hit@K, MRR, NDCG."""

from __future__ import annotations

import numpy as np


def hit_at_k(ranked_labels: list[int], true_label: int, k: int) -> float:
    return float(true_label in ranked_labels[:k])


def mrr(ranked_labels: list[int], true_label: int) -> float:
    for i, lbl in enumerate(ranked_labels, start=1):
        if lbl == true_label:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked_labels: list[int], true_label: int, k: int) -> float:
    top = ranked_labels[:k]
    dcg = 0.0
    for i, lbl in enumerate(top, start=1):
        rel = 1.0 if lbl == true_label else 0.0
        dcg += rel / np.log2(i + 1)
    idcg = 1.0 / np.log2(2)  # single relevant
    return dcg / idcg if idcg > 0 else 0.0


def aggregate_metrics(
    all_ranked: list[list[int]],
    true_labels: list[int],
    ks: list[int] | None = None,
) -> dict[str, float]:
    ks = ks or [1, 5, 10]
    out: dict[str, float] = {}
    for k in ks:
        hits = [hit_at_k(r, t, k) for r, t in zip(all_ranked, true_labels)]
        out[f"hit@{k}"] = float(np.mean(hits))
        ndcgs = [ndcg_at_k(r, t, k) for r, t in zip(all_ranked, true_labels)]
        out[f"ndcg@{k}"] = float(np.mean(ndcgs))
    out["mrr"] = float(np.mean([mrr(r, t) for r, t in zip(all_ranked, true_labels)]))
    return out
