"""Tie-free submission scores and format checks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl


def rank_scores(cand_off: np.ndarray, score: np.ndarray, secondary: np.ndarray | None = None) -> np.ndarray:
    """Replace scores by their rank inside the feed (0 = worst), breaking ties by
    `secondary` and then by row order, so that no two candidates of a feed are tied
    (the evaluator puts negatives first among equal scores)."""
    cand_off = np.asarray(cand_off, dtype=np.int64)
    sizes = np.diff(cand_off)
    group = np.repeat(np.arange(len(sizes)), sizes)
    keys = [np.arange(len(score))]
    if secondary is not None:
        keys.append(np.asarray(secondary, dtype=np.float64))
    order = np.lexsort((*keys, np.asarray(score, dtype=np.float64), group))
    ranks = np.empty(len(score), dtype=np.float32)
    ranks[order] = np.arange(len(score)) - cand_off[group[order]]
    return ranks


def write_submission(feed_id: np.ndarray, item_id: np.ndarray, score: np.ndarray, path: Path, sample: Path) -> pl.DataFrame:
    frame = pl.DataFrame({
        "feed_id": np.asarray(feed_id, dtype=np.int32),
        "item_id": np.asarray(item_id, dtype=np.int32),
        "score": np.asarray(score, dtype=np.float32),
    })
    if frame.select(pl.struct("feed_id", "item_id").is_duplicated().any()).item():
        raise ValueError("duplicate (feed_id, item_id) pairs")
    if not frame["score"].is_finite().all():
        raise ValueError("non-finite scores")
    template = pl.read_parquet(sample, columns=["feed_id", "item_id"])
    joined = template.join(frame, on=["feed_id", "item_id"], how="left", validate="1:1")
    if len(template) != len(frame) or joined["score"].null_count():
        raise ValueError("submission keys do not match sample_submission")
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(path, compression="zstd")
    return frame
