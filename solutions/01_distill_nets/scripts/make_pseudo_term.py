"""Features of the pseudo-audience term for scripts/apply_score_term.py --raw (2026-11-14): from per-row
(has, cos) arrays — has = cold candidate with a pseudo-audience, cos = cos(user, unit(P - user)) with P = exposure sum +
20 x the K-10 neighbour audience (scripts/build_pseudo_audience.py --knn 10 --lam 20 --numerator) — write per split two
columns: has, and the within-feed z of cos over the feed's cold rows (0 elsewhere). Val evidence: +0.00044 over B-rich,
8 of 8 halves positive (min +0.00007), day 0 -> 2 / 2 -> 0 +0.00035 / +0.00035.
    python -I scripts/make_pseudo_term.py COS_VAL.npy COS_TEST.npy OUT_DIR
"""
import sys
from pathlib import Path

import numpy as np


def within_group_z(off: np.ndarray, v: np.ndarray, m: np.ndarray) -> np.ndarray:
    size = np.diff(off); n = len(size); feed = np.repeat(np.arange(n), size)
    v = np.where(m, v.astype(np.float64), 0.0); cnt = np.bincount(feed, m, n)
    mu = np.bincount(feed, v, n) / np.maximum(cnt, 1); c = np.where(m, v - mu[feed], 0.0)
    sd = np.sqrt(np.bincount(feed, c * c, n) / np.maximum(cnt, 1))
    return np.where(m, c / (sd[feed] + 1e-6), 0.0)


out = Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
for split, path in (("val", sys.argv[1]), ("test", sys.argv[2])):
    a = np.load(path).astype(np.float64); has = a[:, 0] > 0; off = np.load(f"data/compact/{split}/cand_off.npy")
    assert len(a) == off[-1], (split, len(a), off[-1])
    feat = np.stack([has.astype(np.float64), within_group_z(off, a[:, 1], has)], 1).astype(np.float32)
    np.save(out / f"{split}_pseudo_term.npy", feat)
    print(f"{split}: rows {len(a)}, cold with a pseudo-audience {has.mean():.3f}", flush=True)
