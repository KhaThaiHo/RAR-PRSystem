#!/usr/bin/env python3
"""Predict top-K journals for manuscripts in a CSV split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.pipeline.inference import rank_candidates_for_query
from src.encoders.factory import create_encoder
from src.evaluation.metrics import aggregate_metrics
from src.pipeline.indices import load_indices
from src.pipeline.training_data import load_split_with_embeddings
from src.ranker.factory import create_ranker
from src.retrieval.hybrid import HybridRetriever


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()

    cfg = load_config(ROOT / args.config)
    scale = cfg.get("scale", {})
    split_path = cfg["data"][f"{args.split}_path"]

    vec_path = ROOT / cfg["training"]["artifacts_dir"] / "tfidf_vectorizer.joblib"
    encoder = create_encoder(cfg["encoder"], vectorizer_path=vec_path)
    paper_emb, paper_labels, journal_emb, journal_ids, journals = load_indices(
        ROOT / cfg["retrieval"]["paper_index_path"],
        ROOT / cfg["retrieval"]["journal_index_path"],
        ROOT / cfg["data"]["journals_path"],
    )
    retriever = HybridRetriever(
        paper_embeddings=paper_emb,
        paper_journal_labels=paper_labels,
        journal_embeddings=journal_emb,
        journal_ids=journal_ids,
        journals=journals,
        top_n_papers=cfg["retrieval"]["top_n_papers"],
        top_m_prototypes=cfg["retrieval"]["top_m_prototypes"],
        top_k_scope=cfg["retrieval"]["top_k_scope"],
        top_k_category=cfg["retrieval"]["top_k_category"],
        search_chunk_size=scale.get("search_chunk_size", 50_000),
    )
    ranker = create_ranker(cfg["ranker"])
    ranker.load(ROOT / cfg["ranker"]["model_path"], ROOT / cfg["ranker"]["feature_names_path"])

    manuscripts, embeddings = load_split_with_embeddings(
        ROOT / split_path,
        encoder,
        max_rows=scale.get(f"max_{args.split}_rows"),
        csv_chunksize=scale.get("csv_chunksize", 10_000),
        encode_batch_rows=scale.get("encode_batch_rows", 2000),
    )
    journal_id_to_index = {int(jid): i for i, jid in enumerate(journal_ids)}

    results = []
    ranked_all = []
    truths = []
    for ms, q_emb in zip(manuscripts, embeddings):
        order = rank_candidates_for_query(
            ms, q_emb, retriever, ranker, journals,
            paper_emb, paper_labels, journal_emb, journal_ids,
            journal_id_to_index, top_k_final=args.top_k,
        )
        row = {
            "title": ms.title[:80],
            "true_label": ms.label,
            "recommended": order,
        }
        results.append(row)
        if ms.label is not None:
            ranked_all.append(order)
            truths.append(ms.label)

    out_path = ROOT / cfg["training"]["artifacts_dir"] / f"{args.split}_predictions.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))

    if truths:
        metrics = aggregate_metrics(ranked_all, truths, ks=[1, 5, 10])
        print(json.dumps(metrics, indent=2))
        (ROOT / cfg["training"]["artifacts_dir"] / f"{args.split}_metrics.json").write_text(
            json.dumps(metrics, indent=2)
        )

    # CSV summary
    df = pd.DataFrame([
        {"Title": r["title"], "TrueLabel": r["true_label"], "Top1": r["recommended"][0] if r["recommended"] else None,
         "Top5": ",".join(map(str, r["recommended"][:5]))}
        for r in results
    ])
    csv_path = ROOT / cfg["training"]["artifacts_dir"] / f"{args.split}_top_predictions.csv"
    df.to_csv(csv_path, index=False)
    print(f"Saved predictions to {out_path} and {csv_path}")


if __name__ == "__main__":
    main()
