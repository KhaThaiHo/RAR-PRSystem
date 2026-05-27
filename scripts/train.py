#!/usr/bin/env python3
"""End-to-end training: build indices -> features -> LambdaMART."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.encoders.factory import create_encoder
from src.evaluation.metrics import aggregate_metrics
from src.features.pair_features import FEATURE_NAMES
from src.pipeline.indices import build_indices
from src.pipeline.inference import rank_candidates_for_query
from src.pipeline.training_data import build_ranking_dataset, load_split_with_embeddings
from src.ranker.factory import create_ranker
from src.retrieval.hybrid import HybridRetriever


def main():
    parser = argparse.ArgumentParser(description="Train journal recommendation ranker")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(ROOT / args.config)
    scale = cfg.get("scale", {})
    artifacts = ROOT / cfg["training"]["artifacts_dir"]
    artifacts.mkdir(parents=True, exist_ok=True)

    enc_cfg = cfg["encoder"]
    backend = enc_cfg.get("backend", "specter2")
    print(f"=== Step 1: Encode manuscripts & build indices (encoder={backend}) ===")
    encoder = create_encoder(enc_cfg)
    device = getattr(encoder, "device", "cpu")
    print(f"  Active device: {device}")
    paper_emb, paper_labels, journal_emb, journal_ids, journals = build_indices(
        train_path=ROOT / cfg["data"]["train_path"],
        journals_path=ROOT / cfg["data"]["journals_path"],
        encoder=encoder,
        paper_index_path=ROOT / cfg["retrieval"]["paper_index_path"],
        journal_index_path=ROOT / cfg["retrieval"]["journal_index_path"],
        csv_chunksize=scale.get("csv_chunksize", 10_000),
        encode_batch_rows=scale.get("encode_batch_rows", 2000),
        corpus_max_papers=scale.get("corpus_max_papers"),
        corpus_seed=scale.get("corpus_seed", 42),
        search_chunk_size=scale.get("search_chunk_size", 50_000),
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

    print("=== Step 2: Build ranking training data ===")
    train_ms, train_emb = load_split_with_embeddings(
        ROOT / cfg["data"]["train_path"],
        encoder,
        max_rows=scale.get("max_train_rows"),
        csv_chunksize=scale.get("csv_chunksize", 10_000),
        encode_batch_rows=scale.get("encode_batch_rows", 2000),
    )
    X_train, y_train, group_train = build_ranking_dataset(
        manuscripts=train_ms,
        query_embeddings=train_emb,
        retriever=retriever,
        journals=journals,
        paper_embeddings=paper_emb,
        paper_journal_labels=paper_labels,
        journal_embeddings=journal_emb,
        journal_ids=journal_ids,
        negative_sample_ratio=cfg["training"]["negative_sample_ratio"],
        min_candidates=cfg["training"]["min_candidates"],
        top_k=cfg["features"]["top_k_sim"],
        recency_decay=cfg["features"]["recency_decay"],
        max_queries=scale.get("max_train_queries"),
        show_progress=bool(scale.get("show_progress", False)),
    )

    val_ms, val_emb = load_split_with_embeddings(
        ROOT / cfg["data"]["val_path"],
        encoder,
        max_rows=scale.get("max_val_rows"),
        csv_chunksize=scale.get("csv_chunksize", 10_000),
        encode_batch_rows=scale.get("encode_batch_rows", 2000),
    )
    X_val, y_val, group_val = build_ranking_dataset(
        manuscripts=val_ms,
        query_embeddings=val_emb,
        retriever=retriever,
        journals=journals,
        paper_embeddings=paper_emb,
        paper_journal_labels=paper_labels,
        journal_embeddings=journal_emb,
        journal_ids=journal_ids,
        negative_sample_ratio=cfg["training"]["negative_sample_ratio"],
        min_candidates=cfg["training"]["min_candidates"],
        top_k=cfg["features"]["top_k_sim"],
        recency_decay=cfg["features"]["recency_decay"],
        exclude_self=False,
        max_queries=scale.get("max_val_queries"),
        show_progress=bool(scale.get("show_progress", False)),
    )

    print(f"Train: {X_train.shape[0]} pairs, {len(group_train)} queries")
    print(f"Val:   {X_val.shape[0]} pairs, {len(group_val)} queries")

    print("=== Step 3: Train ranker ===")
    ranker = create_ranker(cfg["ranker"])
    ranker.fit(
        X_train, y_train, group_train,
        X_val, y_val, group_val,
        feature_names=FEATURE_NAMES,
    )
    ranker.save(
        ROOT / cfg["ranker"]["model_path"],
        ROOT / cfg["ranker"]["feature_names_path"],
    )

    print("=== Step 4: Evaluate on validation ===")
    journal_id_to_index = {int(jid): i for i, jid in enumerate(journal_ids)}
    ranked = []
    truths = []
    for i, (ms, q_emb) in enumerate(zip(val_ms, val_emb)):
        if ms.label is None:
            continue
        order = rank_candidates_for_query(
            ms, q_emb, retriever, ranker, journals,
            paper_emb, paper_labels, journal_emb, journal_ids,
            journal_id_to_index, top_k_final=10, exclude_idx=None,
        )
        ranked.append(order)
        truths.append(ms.label)

    metrics = aggregate_metrics(ranked, truths, ks=[1, 5, 10])
    print("Validation metrics:", json.dumps(metrics, indent=2))
    (artifacts / "val_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Model saved to {cfg['ranker']['model_path']}")


if __name__ == "__main__":
    main()
