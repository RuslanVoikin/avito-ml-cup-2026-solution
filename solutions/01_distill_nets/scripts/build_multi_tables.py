"""Per split: table of CONCATENATED behavioural item vectors from several vector models (items.npy + vectors.npy each),
zeros where an item has no vector in one of the models, rows for items with a vector in ANY model, a zero row for "no
vector", int32 row indices -> <out>/<split>_i2v.npz — the build_i2v_tables.py format, so GpuSplit / train_nn.py
--i2v-dir read it unchanged (i2v_dim = the summed width). Multi-vector students (2026-11-12): item2vec + audience.

    python -I scripts/build_multi_tables.py runs/multi_tables runs/i2v_model,runs/aud_model data/compact/train_000_063 ...
"""
import sys
import time
from pathlib import Path

import numpy as np


def main(out: Path, models: list[Path], splits: list[Path]) -> None:
    started = time.time()
    vecs = [np.load(m / "vectors.npy", mmap_mode="r") for m in models]
    items = [np.load(m / "items.npy").astype(np.int64) for m in models]
    dims = [v.shape[1] for v in vecs]
    out.mkdir(parents=True, exist_ok=True)
    for p in splits:
        ci = np.load(p / "cand_item.npy").astype(np.int64)
        hi = np.load(p / "hist_item.npy").astype(np.int64)
        u = np.unique(np.concatenate([ci, hi]))
        found, has_any = [], np.zeros(len(u), bool)
        for it in items:
            pos = np.minimum(np.searchsorted(it, u), len(it) - 1)
            h = it[pos] == u
            found.append((pos, h))
            has_any |= h
        keep = u[has_any]
        k = len(keep)
        table = np.zeros((k + 1, sum(dims)), np.float16)  # last row: no vector at all
        col, shares = 0, []
        for (pos, h), v, width in zip(found, vecs, dims):
            hk = h[has_any]  # kept rows that have this model's vector
            table[np.flatnonzero(hk), col:col + width] = np.asarray(v[pos[has_any][hk]], dtype=np.float16)
            col += width
            shares.append(float(hk.mean()) if k else 0.0)

        def idx(x: np.ndarray) -> np.ndarray:
            q = np.minimum(np.searchsorted(keep, x), max(k - 1, 0))
            return np.where((k > 0) & (keep[q] == x), q, k).astype(np.int32)

        c, h = idx(ci), idx(hi)
        np.savez(out / f"{p.name}_i2v.npz", table=table, cand_idx=c, hist_idx=h)
        print(f"{p.name}: table {k} x {sum(dims)}, per-model share of rows {[round(s, 3) for s in shares]}, candidates with a "
              f"vector {np.mean(c < k):.3f}, history events {np.mean(h < k):.3f}, {round(time.time() - started)} s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), [Path(m) for m in sys.argv[2].split(",")], [Path(a) for a in sys.argv[3:]])
