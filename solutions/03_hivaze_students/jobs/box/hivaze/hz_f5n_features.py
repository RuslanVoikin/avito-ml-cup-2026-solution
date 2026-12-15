"""hivaze + OUR f5 forward dynamics (26.11).

hivaze feeds the RAW f5 of the candidate row (dense block) but not the f5 forward echo, which its authors classed as a leak. Our F5N family
gets it through 19 --xfeat-dir columns (/workspace/avito/xfeat_f5n: test-faithful randomized-pool dynamics for train, the split's own
for val / test; float16, no NaN, values in [-1, 1.2]). This script:
  1. checks that hivaze's flat candidate rows equal ours item by item (else maps them by feed_id and checks again);
  2. writes the 19 columns into hivaze's feature cache as pre-computed inputs f5n_00 .. f5n_18 (float32, hivaze row order);
  3. writes configs/recipes/model_full_noenc_f5n.toml (full_noenc + the 19 inputs, clip_10 = unchanged values) and
     configs/recipes/teacher_hard_label_noenc_f5n.toml (teacher_hard_label_noenc on that view).
    cd /workspace/hivaze && .venv/bin/python -I /workspace/agents/main/hivaze/hz_f5n_features.py
"""
import re
import time
from pathlib import Path

import numpy as np

T0 = time.time()
HZ = Path("/workspace/hivaze")
FC, FL, RC = HZ / "artifacts/feature_cache", HZ / "artifacts/data/flat", HZ / "configs/recipes"
DC, XF = Path("/workspace/avito/data/compact"), Path("/workspace/avito/xfeat_f5n")
CHUNKS = ["train_000_063", "train_064_127", "train_128_191", "train_192_255", "train_256_319", "train_320_383", "train_384_447",
          "train_448_511"]
NCOL = 19


def log(msg):
    print(f"[{time.time() - T0:6.0f} s] {msg}", flush=True)


def row_map(split, names):
    """None when hivaze's rows are ours in the same order, else the permutation hivaze row -> our row."""
    items = np.concatenate([np.load(DC / n / "cand_item.npy") for n in names]).astype(np.int32)
    hz = np.load(FL / split / "cand_item_id.npy").astype(np.int32)
    if len(items) == len(hz) and np.array_equal(items, hz):
        log(f"{split}: {len(hz):,} rows, identical order")
        return None, len(hz)
    import polars as pl
    feeds = pl.read_parquet(FL / split / "feeds.parquet")
    hfid, hsize = feeds["feed_id"].to_numpy().astype(np.int64), feeds["M"].to_numpy().astype(np.int64)
    fids, starts, sizes, base = [], [], [], 0
    for n in names:
        off = np.load(DC / n / "cand_off.npy").astype(np.int64)
        fids.append(np.load(DC / n / "feed_id.npy").astype(np.int64))
        starts.append(off[:-1] + base)
        sizes.append(np.diff(off))
        base += off[-1]
    ofid, ostart, osize = np.concatenate(fids), np.concatenate(starts), np.concatenate(sizes)
    order = np.argsort(ofid)
    idx = order[np.searchsorted(ofid[order], hfid)]
    assert np.array_equal(ofid[idx], hfid), f"{split}: feed ids differ"
    assert np.array_equal(osize[idx], hsize), f"{split}: feed sizes differ"
    perm = np.repeat(ostart[idx] - np.r_[0, np.cumsum(hsize)[:-1]], hsize) + np.arange(int(hsize.sum()))
    assert np.array_equal(items[perm], hz), f"{split}: items differ after the feed-id map"
    log(f"{split}: {len(hz):,} rows, re-ordered by feed id (checked item by item)")
    return perm, len(hz)


def write_split(split):
    names = CHUNKS if split == "train" else [split]
    perm, n_rows = row_map(split, names)
    parts = [np.load(XF / f"{n}_x.npy", mmap_mode="r") for n in names]
    assert sum(len(p) for p in parts) == n_rows and all(p.shape[1] == NCOL for p in parts), split
    cols = np.empty((NCOL, n_rows), np.float16)
    base = 0
    for p in parts:
        a = np.asarray(p)
        cols[:, base:base + len(a)] = a.T
        base += len(a)
        del a
    out = FC / split
    for k in range(NCOL):
        v = (cols[k] if perm is None else cols[k][perm]).astype(np.float32)
        assert np.isfinite(v).all(), (split, k)
        tmp = out / f".f5n_{k:02d}.tmp"
        with open(tmp, "wb") as fh:
            np.save(fh, v)
        tmp.rename(out / f"f5n_{k:02d}.npy")
    log(f"{split}: written {NCOL} columns f5n_00..f5n_{NCOL - 1:02d}")


def write_recipes():
    src = (RC / "model_full_noenc.toml").read_text()
    start = src.index("inputs = [")
    end = src.index("\n]", start)
    add = ("\n  # PATCH (our box, 26.11): OUR f5 forward dynamics = the F5N family's 19 xfeat_f5n columns (train: test-faithful randomized\n"
           "  # pool; val / test: the split itself), raw values in [-1, 1.2]. hivaze classed this signal as a leak and left it out.\n"
           + "".join(f'  {{ file = "f5n_{k:02d}", scaling = "clip_10" }},\n' for k in range(NCOL))).rstrip("\n")
    model = ("# PATCH (our box, 26.11): full_noenc + 19 pre-computed inputs of OUR f5 forward dynamics (f5n_00 .. f5n_18).\n"
             + src[:end] + add + src[end:])
    (RC / "model_full_noenc_f5n.toml").write_text(model)
    teacher = (RC / "teacher_hard_label_noenc.toml").read_text()
    new = re.sub(r'^model = "full_noenc"', 'model = "full_noenc_f5n"', teacher, count=1, flags=re.M)
    assert new != teacher, "model line not found in teacher_hard_label_noenc.toml"
    (RC / "teacher_hard_label_noenc_f5n.toml").write_text(
        "# PATCH (our box, 26.11): teacher_hard_label_noenc on the full_noenc_f5n view (+ our 19 f5 dynamics inputs).\n" + new)
    log("recipes written: model_full_noenc_f5n.toml, teacher_hard_label_noenc_f5n.toml")


def main():
    write_recipes()
    for split in ("val", "test", "train"):
        write_split(split)
    log("done")


if __name__ == "__main__":
    main()
