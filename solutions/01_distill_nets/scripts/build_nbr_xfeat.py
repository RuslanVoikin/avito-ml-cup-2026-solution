"""Neighbour-CF term as a student INPUT (2026-11-14): per split, from the numerator pseudo-audience tables of
scripts/build_pseudo_audience.py (--knn 10 --lam 20 --numerator; train chunks with --group-feeds so that their pools
mirror a test-sized split), write <out>/<split>_x.npy (float32, 2 columns, row-aligned with the candidates):
    has   1 for a cold candidate with a pseudo-audience row
    z     within-feed z (over the feed's cold rows) of cos(u, unit(P - u)), u = unit user embedding (leave-own-feed-out)
= exactly the features of the post-hoc term in runs/blend-54-b-rich-nbr (scripts/make_pseudo_term.py), for --xfeat-dir.
Post-hoc evidence on val: +0.00038 over Brich (8 halves, min -0.00008), growing on test-like mixes (public-like +0.00075).

    python -I scripts/build_nbr_xfeat.py PSEUDO_DIR OUT_DIR data/compact/train_000_063 ... data/compact/val data/compact/test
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


def main() -> None:
    pseudo, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    for path in sys.argv[3:]:
        name = Path(path).name
        z = np.load(pseudo / f"{name}_i2v.npz"); ci = z["cand_idx"]; P = z["table"]; miss = P.shape[0] - 1
        off = np.load(f"{path}/cand_off.npy"); feed = np.repeat(np.arange(len(off) - 1), np.diff(off))
        assert len(ci) == off[-1], (name, len(ci), off[-1])
        U = np.asarray(np.load(f"{path}/user_emb.npy", mmap_mode="r"), dtype=np.float32)
        U /= np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-6)
        has = ci < miss; rows = np.flatnonzero(has); cos = np.zeros(len(ci), np.float32)
        for s in range(0, len(rows), 4_000_000):  # chunks: train chunks hold ~30M rows
            r = rows[s:s + 4_000_000]; u = U[feed[r]]
            v = P[ci[r]].astype(np.float32) - u; v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)
            cos[r] = (v * u).sum(1)
        x = np.stack([has.astype(np.float32), within_group_z(off, cos, has).astype(np.float32)], 1)
        np.save(out / f"{name}_x.npy", x)
        print(f"{name}: rows {len(ci)}, cold with a pseudo-audience {has.mean():.3f}, z sd {x[has, 1].std():.3f}", flush=True)


if __name__ == "__main__":
    main()
