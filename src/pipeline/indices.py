"""Build and load embedding indices — chunked + memmap for large corpora."""

from __future__ import annotations

import json
import random
from pathlib import Path

import joblib
import numpy as np

from src.data.dataset import count_csv_rows, iter_manuscript_chunks, load_journals


def build_indices(
    train_path: str | Path,
    journals_path: str | Path,
    encoder,
    paper_index_path: str | Path,
    journal_index_path: str | Path,
    *,
    csv_chunksize: int = 10_000,
    encode_batch_rows: int = 2000,
    corpus_max_papers: int | None = None,
    corpus_seed: int = 42,
    search_chunk_size: int = 50_000,
):
    train_path = Path(train_path)
    paper_index_path = Path(paper_index_path)
    journal_index_path = Path(journal_index_path)
    paper_index_path.parent.mkdir(parents=True, exist_ok=True)

    journals = load_journals(journals_path)
    journal_ids = np.array(sorted(journals.keys()), dtype=np.int32)
    journal_texts = [journals[int(jid)].scope_text() for jid in journal_ids]

    if hasattr(encoder, "fit_on_text_chunks"):
        if not getattr(encoder, "_fitted", False):
            encoder.fit_on_text_chunks(
                (texts for _, texts in iter_manuscript_chunks(train_path, csv_chunksize))
            )
        journal_embeddings = encoder.encode_dense_batch(journal_texts)
    else:
        journal_embeddings = encoder.encode(journal_texts)

    np.savez(journal_index_path, embeddings=journal_embeddings, journal_ids=journal_ids)

    total_rows = count_csv_rows(train_path)
    index_rows = total_rows
    keep_positions: set[int] | None = None
    if corpus_max_papers is not None and total_rows > corpus_max_papers:
        rng = random.Random(corpus_seed)
        keep_positions = set(rng.sample(range(total_rows), corpus_max_papers))
        index_rows = corpus_max_papers
        print(f"  Corpus subsample: {index_rows:,} / {total_rows:,} papers for retrieval index")

    dim = journal_embeddings.shape[1]
    emb_mmap_path = paper_index_path.with_suffix(".mmap")
    mmap = np.memmap(emb_mmap_path, dtype=np.float32, mode="w+", shape=(index_rows, dim))
    labels_list: list[int] = []
    write_i = 0
    global_i = 0

    print(f"  Encoding {total_rows:,} rows -> index size {index_rows:,}, dim={dim}")
    for manuscripts, texts in iter_manuscript_chunks(train_path, csv_chunksize):
        if hasattr(encoder, "encode_sparse"):
            sparse_batch = encoder.encode_sparse(texts)
            for local_i, ms in enumerate(manuscripts):
                if keep_positions is not None and global_i not in keep_positions:
                    global_i += 1
                    continue
                mmap[write_i] = sparse_batch[local_i].toarray().ravel().astype(np.float32)
                labels_list.append(int(ms.label) if ms.label is not None else -1)
                write_i += 1
                global_i += 1
                if write_i >= index_rows:
                    break
        else:
            dense = encoder.encode(texts)
            for local_i, ms in enumerate(manuscripts):
                if keep_positions is not None and global_i not in keep_positions:
                    global_i += 1
                    continue
                mmap[write_i] = dense[local_i]
                labels_list.append(int(ms.label) if ms.label is not None else -1)
                write_i += 1
                global_i += 1
                if write_i >= index_rows:
                    break
        if write_i >= index_rows:
            break
        if write_i % 50_000 == 0 and write_i > 0:
            print(f"  ... {write_i:,} papers indexed")

    mmap.flush()
    paper_labels = np.array(labels_list, dtype=np.int32)
    np.savez(paper_index_path.with_suffix(".labels.npz"), labels=paper_labels)

    meta = {
        "n_papers": int(write_i),
        "dim": int(dim),
        "emb_path": emb_mmap_path.name,
        "total_csv_rows": int(total_rows),
        "subsampled": keep_positions is not None,
        "search_chunk_size": search_chunk_size,
    }
    paper_index_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))

    if hasattr(encoder, "save"):
        encoder.save(paper_index_path.parent / "tfidf_vectorizer.joblib")
    elif hasattr(encoder, "_vectorizer"):
        joblib.dump(encoder._vectorizer, paper_index_path.parent / "tfidf_vectorizer.joblib")

    print(f"  Paper index: {emb_mmap_path} ({write_i:,} x {dim})")
    return mmap, paper_labels, journal_embeddings, journal_ids, journals


def load_indices(
    paper_index_path: str | Path,
    journal_index_path: str | Path,
    journals_path: str | Path,
):
    paper_index_path = Path(paper_index_path)
    journal_data = np.load(journal_index_path)
    journals = load_journals(journals_path)

    meta_path = paper_index_path.with_suffix(".meta.json")
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        labels = np.load(paper_index_path.with_suffix(".labels.npz"))["labels"]
        emb_path = paper_index_path.parent / meta["emb_path"]
        paper_embeddings = np.memmap(
            emb_path, dtype=np.float32, mode="r", shape=(meta["n_papers"], meta["dim"])
        )
    else:
        paper_data = np.load(paper_index_path)
        paper_embeddings = paper_data["embeddings"]
        labels = paper_data["labels"]

    return (
        paper_embeddings,
        labels,
        journal_data["embeddings"],
        journal_data["journal_ids"],
        journals,
    )
