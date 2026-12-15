"""Compact CSR representation of a competition split.

A converted split is a directory of .npy arrays:
- per feed (length F): feed_id, timestamp, user_id, user_emb [F, 128] int8,
  cand_off / hist_off [F + 1] int64 offsets into the flat arrays below;
- per candidate (length N): cand_item, cand_cat, cand_f [N, 5], cand_emb,
  cand_target (train/val), cand_pos (train);
- per history event (length H, newest first within a feed): hist_item,
  hist_cat, hist_etype, hist_esrc, hist_emb;
- emb [E, 128] int8: only the embedding rows referenced by this split, with
  cand_emb / hist_emb remapped into it (-1 still means "no embedding"),
  emb_inv_norm [E] float32: 1 / L2 norm of each row (0 for zero rows).
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

EMB_DIM = 128
FLOAT_FEATURES = ["f1", "f2", "f3", "f4", "f5"]
FEED_COLUMNS = {"feed_id": np.int32, "timestamp": np.int32, "user_id": np.int32}
CAND_COLUMNS = {
    "item_id": ("cand_item", np.int32),
    "category_id": ("cand_cat", np.int8),
    "item_id__embedding_idx": ("cand_emb", np.int32),
    "target": ("cand_target", np.int8),
    "pos": ("cand_pos", np.int16),
}
HIST_COLUMNS = {
    "history__item_id": ("hist_item", np.int32),
    "history__category_id": ("hist_cat", np.int8),
    "history__event_type": ("hist_etype", np.int8),
    "history__event_source": ("hist_esrc", np.int8),
    "history__item_id__embedding_idx": ("hist_emb", np.int32),
}


def _list_values(table, name: str, dtype) -> tuple[np.ndarray, np.ndarray]:
    column = table.column(name).combine_chunks()
    values = column.flatten().to_numpy(zero_copy_only=False).astype(dtype, copy=False)
    lengths = pc.fill_null(pc.list_value_length(column), 0).to_numpy(zero_copy_only=False).astype(np.int64)
    return values, lengths


def _read_part(path: Path) -> dict[str, np.ndarray]:
    table = pq.read_table(path)
    names = set(table.column_names)
    out = {name: table.column(name).to_numpy().astype(dtype) for name, dtype in FEED_COLUMNS.items()}
    user_emb, user_len = _list_values(table, "user_embedding", np.int8)
    if not (user_len == EMB_DIM).all():
        raise ValueError(f"{path}: user_embedding must have {EMB_DIM} components")
    out["user_emb"] = user_emb.reshape(-1, EMB_DIM)

    cand_len = None
    for column, (name, dtype) in CAND_COLUMNS.items():
        if column not in names:
            continue
        out[name], lengths = _list_values(table, column, dtype)
        if cand_len is not None and not np.array_equal(lengths, cand_len):
            raise ValueError(f"{path}: candidate column {column} is misaligned")
        cand_len = lengths
    out["cand_f"] = np.stack([_list_values(table, f, np.float32)[0] for f in FLOAT_FEATURES], axis=1)
    out["cand_len"] = cand_len

    hist_len = None
    for column, (name, dtype) in HIST_COLUMNS.items():
        out[name], lengths = _list_values(table, column, dtype)
        if hist_len is not None and not np.array_equal(lengths, hist_len):
            raise ValueError(f"{path}: history column {column} is misaligned")
        hist_len = lengths
    out["hist_len"] = hist_len
    return out


def open_embeddings(split_dir: Path) -> np.memmap:
    meta = json.loads((split_dir / "item_embeddings" / "data.meta").read_text())
    return np.memmap(
        split_dir / "item_embeddings" / "data.memmap",
        dtype=meta["dtype"],
        mode="r",
        shape=tuple(meta["shape"]),
        order=meta["order"],
    )


def convert_split(split_dir: Path, out_dir: Path, parts: slice = slice(None)) -> dict:
    """Convert a slice of the parquet parts (sorted by name) and their embeddings."""
    files = sorted((split_dir / "impressions").glob("part-*.parquet"))[parts]
    if not files:
        raise FileNotFoundError(f"no parquet parts selected in {split_dir}")
    chunks = defaultdict(list)
    for path in files:
        for name, values in _read_part(path).items():
            chunks[name].append(values)
    data = {name: np.concatenate(values) for name, values in chunks.items()}
    data["cand_off"] = np.concatenate([[0], np.cumsum(data.pop("cand_len"))]).astype(np.int64)
    data["hist_off"] = np.concatenate([[0], np.cumsum(data.pop("hist_len"))]).astype(np.int64)

    # Keep only referenced embedding rows; sorted gather reads the memmap sequentially.
    source = open_embeddings(split_dir)
    referenced = np.concatenate([data["cand_emb"], data["hist_emb"]])
    rows = np.unique(referenced[referenced >= 0])
    emb = np.asarray(source[rows])
    for name in ("cand_emb", "hist_emb"):
        idx = data[name]
        data[name] = np.where(idx >= 0, np.searchsorted(rows, np.maximum(idx, 0)), -1).astype(np.int32)
    norms = np.concatenate([
        np.linalg.norm(emb[i : i + 1_000_000].astype(np.float32), axis=1) for i in range(0, len(emb), 1_000_000)
    ])
    data["emb"] = emb
    data["emb_inv_norm"] = np.divide(1.0, norms, out=np.zeros_like(norms), where=norms > 0).astype(np.float32)

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, values in data.items():
        np.save(out_dir / f"{name}.npy", values)
    meta = {
        "source": str(split_dir),
        "parts": [p.name for p in files],
        "feeds": int(len(data["feed_id"])),
        "candidates": int(data["cand_off"][-1]),
        "history_events": int(data["hist_off"][-1]),
        "embedding_rows": int(len(emb)),
        "has_target": "cand_target" in data,
        "has_pos": "cand_pos" in data,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


class Split:
    """Lazy, memory-mapped access to a converted split: `split.cand_f`, `split.emb`, ..."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.meta = json.loads((self.path / "meta.json").read_text())
        self._cache: dict[str, np.ndarray] = {}

    def __getattr__(self, name: str) -> np.ndarray:
        if name.startswith("_"):
            raise AttributeError(name)
        if name not in self._cache:
            file = self.path / f"{name}.npy"
            if not file.exists():
                raise AttributeError(f"{self.path.name} has no array {name!r}")
            self._cache[name] = np.load(file, mmap_mode="r")
        return self._cache[name]

    def has(self, name: str) -> bool:
        return (self.path / f"{name}.npy").exists()

    @property
    def n_feeds(self) -> int:
        return self.meta["feeds"]

    def feed_index(self) -> np.ndarray:
        """Feed number (0..F-1) of every candidate row."""
        return np.repeat(np.arange(self.n_feeds, dtype=np.int32), np.diff(self.cand_off))
