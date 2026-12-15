"""Competition NDCG and paired comparison of rankings.

Conventions of the official evaluator: binary gains, discount 1/log2(rank + 1)
with ranks from 1, candidates sorted by score descending, equal scores put
negatives before positives, feeds without positives score 1, plain mean over feeds.
"""

from __future__ import annotations

import numpy as np

VARIANTS = {
    "ndcg": (None, None),  # CatBoost NDCG:type=Base, calculate_metrics.py "ndcg"
    "ndcg@30": (30, 30),  # NDCG:top=30
    "dcg_full/idcg@30": (None, 30),  # literal reading of the rules text
}


def ndcg_per_feed(cand_off: np.ndarray, target: np.ndarray, score: np.ndarray, variant: str = "ndcg") -> np.ndarray:
    """NDCG of every feed; rows of feed f are cand_off[f]:cand_off[f + 1]."""
    k, idcg_k = VARIANTS[variant]
    cand_off = np.asarray(cand_off, dtype=np.int64)
    target = np.asarray(target, dtype=np.float64)
    score = np.asarray(score, dtype=np.float64)
    n_feeds = len(cand_off) - 1
    sizes = np.diff(cand_off)
    group = np.repeat(np.arange(n_feeds), sizes)

    order = np.lexsort((target, -score, group))
    rank = np.arange(len(order)) - cand_off[group[order]]  # 0-based rank inside the feed
    discount = 1.0 / np.log2(rank + 2.0)
    if k is not None:
        discount[rank >= k] = 0.0
    dcg = np.bincount(group[order], weights=target[order] * discount, minlength=n_feeds)

    positives = np.bincount(group, weights=target, minlength=n_feeds).astype(np.int64)
    ideal = np.concatenate([[0.0], np.cumsum(1.0 / np.log2(np.arange(sizes.max()) + 2.0))])
    idcg = ideal[positives if idcg_k is None else np.minimum(positives, idcg_k)]
    return np.where(positives > 0, dcg / np.where(idcg > 0, idcg, 1.0), 1.0)


def ndcg(cand_off, target, score, variant: str = "ndcg") -> float:
    return float(ndcg_per_feed(cand_off, target, score, variant).mean())


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict:
    """Bootstrap over feeds of mean(a - b) for per-feed metrics of two models."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n_boot)])
    return {
        "diff": float(diff.mean()),
        "ci95": (float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))),
        "p_not_better": float((means <= 0).mean()),
    }
