"""Load manuscripts and journal metadata."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import pandas as pd


@dataclass
class Manuscript:
    title: str
    abstract: str
    keywords: str
    label: int | None = None

    def text(self) -> str:
        parts = [self.title, self.abstract]
        if self.keywords and str(self.keywords).strip():
            parts.append(str(self.keywords))
        return " ".join(p for p in parts if p)


@dataclass
class Journal:
    journal_id: int
    name: str
    aims: str
    categories: list[str]

    def scope_text(self) -> str:
        return f"{self.name}. {self.aims}"

    def category_text(self) -> str:
        return ", ".join(self.categories)


def _row_to_manuscript(r) -> Manuscript:
    label = int(r["Label"]) if "Label" in r.index and pd.notna(r["Label"]) else None
    return Manuscript(
        title=str(r.get("Title", "")),
        abstract=str(r.get("Abstract", "")),
        keywords=str(r.get("Keywords", "") or ""),
        label=label,
    )


def iter_manuscript_chunks(
    path: str | Path,
    chunksize: int = 10_000,
) -> Iterator[tuple[list[Manuscript], list[str]]]:
    """Stream CSV without loading full file into RAM."""
    for chunk in pd.read_csv(path, chunksize=chunksize):
        manuscripts = [_row_to_manuscript(r) for _, r in chunk.iterrows()]
        texts = [m.text() for m in manuscripts]
        yield manuscripts, texts


def count_csv_rows(path: str | Path) -> int:
    return sum(1 for _ in open(path, encoding="utf-8", errors="replace")) - 1


def load_manuscripts(
    path: str | Path,
    max_rows: int | None = None,
) -> list[Manuscript]:
    if max_rows is not None:
        df = pd.read_csv(path, nrows=max_rows)
        return [_row_to_manuscript(r) for _, r in df.iterrows()]
    rows: list[Manuscript] = []
    for manuscripts, _ in iter_manuscript_chunks(path):
        rows.extend(manuscripts)
    return rows


def load_journals(path: str | Path) -> dict[int, Journal]:
    df = pd.read_csv(path)
    journals: dict[int, Journal] = {}
    for _, r in df.iterrows():
        jid = int(r["Label"])
        cats = [c.strip() for c in str(r.get("Categories", "")).split(",") if c.strip()]
        journals[jid] = Journal(
            journal_id=jid,
            name=str(r.get("Journal", "")),
            aims=str(r.get("Aims", "")),
            categories=cats,
        )
    return journals
