"""Leaderboard proxy: val feeds reweighted to the composition of the test parts.

NDCG depends strongly on the number of candidates (and somewhat on history length),
and test feeds are longer than val feeds. Weighting val feeds by the ratio of cell
frequencies (M bin × H bin × anonymous) brings val to the composition of the test parts.
Public = first ~30% of test feeds by time (equal timestamps stay together).
"""

from __future__ import annotations

import numpy as np
import polars as pl

from avito.io import Split

M_BINS = [10, 20, 35, 50, 75, 100, 150, 200, 250]
H_BINS = [0, 50, 120, 200, 255]


def _cells(split: Split) -> np.ndarray:
    m = np.digitize(np.diff(np.asarray(split.cand_off)), M_BINS, right=True)
    h = np.digitize(np.diff(np.asarray(split.hist_off)), H_BINS, right=True)
    anon = (np.asarray(split.user_id) == 0).astype(np.int64)
    return (m * 10 + h) * 2 + anon


def test_parts(test: Split, public_share: float = 0.3) -> dict[str, np.ndarray]:
    ts = np.asarray(test.timestamp)
    cut = np.sort(ts)[int(public_share * len(ts))]
    return {"public": ts < cut, "private": ts >= cut, "test": np.ones(len(ts), bool)}


def lb_weights(val: Split, test: Split) -> dict[str, np.ndarray]:
    """Per-val-feed weights matching each test part's cell distribution."""
    val_cells, test_cells = _cells(val), _cells(test)
    val_freq = pl.Series(val_cells).value_counts(normalize=True)
    val_freq = dict(zip(val_freq[:, 0].to_list(), val_freq[:, 1].to_list()))
    weights = {}
    for name, mask in test_parts(test).items():
        part = pl.Series(test_cells[mask]).value_counts(normalize=True)
        part = dict(zip(part[:, 0].to_list(), part[:, 1].to_list()))
        weights[name] = np.array([part.get(c, 0.0) / val_freq[c] for c in val_cells.tolist()])
    return weights


def lb_proxy(per_feed: np.ndarray, weights: dict[str, np.ndarray]) -> dict[str, float]:
    return {name: float((per_feed * w).sum() / w.sum()) for name, w in weights.items()}
