"""Per-candidate cosine features of an item-vector model (items.npy + vectors.npy, e.g. item2vec or pretrain_ids.py) for
one split: max / mean / recency-weighted cosine to the feed's history items and the share of history items with a vector
(NaN where the candidate has none) -> <model>/<split>_i2v.parquet. Cheap intrinsic comparison of vector models:

    python -I scripts/score_item_vectors.py runs/gpsd_model_full data/compact/val
"""
import sys
from pathlib import Path

import numpy as np
import polars as pl

from avito.io import Split


def main(model: Path, split_path: Path) -> None:
    keys = np.load(model / "items.npy")
    vectors = np.load(model / "vectors.npy", mmap_mode="r")
    split = Split(split_path)

    def lookup(ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pos = np.clip(np.searchsorted(keys, ids), 0, len(keys) - 1)
        return pos, (keys[pos] == ids) & (ids > 0)

    c_off, h_off = np.asarray(split.cand_off), np.asarray(split.hist_off)
    c_pos, c_ok = lookup(np.asarray(split.cand_item).astype(np.int64))
    h_pos, h_ok = lookup(np.asarray(split.hist_item).astype(np.int64))
    rows = int(c_off[-1])
    best, mean, recent = (np.full(rows, np.nan, dtype=np.float32) for _ in range(3))
    cover = np.zeros(rows, dtype=np.float32)
    for feed in range(len(c_off) - 1):
        a, b, ha, hb = c_off[feed], c_off[feed + 1], h_off[feed], h_off[feed + 1]
        hk = np.flatnonzero(h_ok[ha:hb])
        cover[a:b] = len(hk) / max(hb - ha, 1)
        ck = np.flatnonzero(c_ok[a:b])
        if len(hk) == 0 or len(ck) == 0:
            continue
        sims = (np.asarray(vectors[c_pos[a:b][ck]], dtype=np.float32)
                @ np.asarray(vectors[h_pos[ha:hb][hk]], dtype=np.float32).T)
        decay = 0.97 ** hk.astype(np.float32)  # history is newest first
        best[a + ck] = sims.max(1)
        mean[a + ck] = sims.mean(1)
        recent[a + ck] = (sims * decay).sum(1) / decay.sum()
    out = model / f"{split_path.name}_i2v.parquet"
    pl.DataFrame({"i2v_max": best, "i2v_mean": mean, "i2v_recent": recent, "i2v_cover": cover}).write_parquet(out)
    print(out, "with vector", round(float(np.isfinite(best).mean()), 3))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
