"""Per split: table of behavioural item vectors (items.npy + vectors.npy of an item2vec / pretrain_ids.py model) for the
split's candidate and history items, a zero row for "no vector", and int32 row indices -> <out>/<split>_i2v.npz
(read by GpuSplit through --i2v-dir).

    python -I scripts/build_i2v_tables.py runs/i2v_model runs/i2v_tables data/compact/train_000_063 ... data/compact/test
"""
import os
import sys
import time
from pathlib import Path

import numpy as np


def main(model: Path, out: Path, splits: list[Path], cand_only: bool = False) -> None:
    """cand_only (env CAND_ONLY=1): rows for candidate items only, every history event gets the zero row — for a view that
    must not describe history items (e.g. small audiences, where a history item's only user is often the feed's own user)."""
    started = time.time()
    vec = np.load(model / "vectors.npy", mmap_mode="r")
    items = np.load(model / "items.npy").astype(np.int64)
    out.mkdir(parents=True, exist_ok=True)
    for p in splits:
        ci = np.load(p / "cand_item.npy").astype(np.int64)
        hi = np.load(p / "hist_item.npy").astype(np.int64)
        u = np.unique(ci if cand_only else np.concatenate([ci, hi]))
        pos = np.minimum(np.searchsorted(items, u), len(items) - 1)
        has = items[pos] == u
        keep = u[has]
        k = len(keep)
        table = np.vstack([np.asarray(vec[pos[has]], dtype=np.float16), np.zeros((1, vec.shape[1]), np.float16)])

        def idx(x: np.ndarray) -> np.ndarray:
            q = np.minimum(np.searchsorted(keep, x), max(k - 1, 0))
            return np.where((k > 0) & (keep[q] == x), q, k).astype(np.int32)

        c, h = idx(ci), (np.full(len(hi), k, np.int32) if cand_only else idx(hi))
        np.savez(out / f"{p.name}_i2v.npz", table=table, cand_idx=c, hist_idx=h)
        print(f"{p.name}: table {k}, candidates with a vector {np.mean(c < k):.3f}, history events {np.mean(h < k):.3f}, "
              f"{round(time.time() - started)} s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), [Path(a) for a in sys.argv[3:]], cand_only=os.environ.get("CAND_ONLY") == "1")
