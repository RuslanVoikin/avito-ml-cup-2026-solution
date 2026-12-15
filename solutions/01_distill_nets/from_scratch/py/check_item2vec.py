"""Check of a newly trained item2vec model: its form, and how close its signal on val and test is to the stored model.

    python3 -I check_item2vec.py NEW_MODEL_DIR STORED_MODEL_DIR      (without the stored model only the form is checked)

The vectors themselves cannot be compared: every training ends in its own rotation of the space. What can be compared is the cosine of a candidate
to the history of its feed (<split>_i2v.parquet, written by scripts/build_item2vec.py).
"""
import sys
from pathlib import Path

import numpy as np
import polars as pl

new, stored = Path(sys.argv[1]), Path(sys.argv[2])
items, vectors = np.load(new / "items.npy"), np.load(new / "vectors.npy", mmap_mode="r")
if vectors.shape != (len(items), 64) or not (np.diff(items) > 0).all():
    raise SystemExit(f"wrong form: items {items.shape}, vectors {vectors.shape}")
norm = np.linalg.norm(np.asarray(vectors[:: max(len(items) // 1_000_000, 1)], dtype=np.float32), axis=1)
if not np.isfinite(norm).all() or np.abs(norm - 1).max() > 0.01:
    raise SystemExit(f"vectors are not unit: norms {norm.min()} .. {norm.max()}")
print(f"items with a vector: {len(items):,}")
if not (stored / "items.npy").is_file():
    raise SystemExit(0)
old = np.load(stored / "items.npy")
print(f"stored model: {len(old):,}, in both {len(np.intersect1d(items, old, assume_unique=True)):,}")
for split in ("val", "test"):
    a, b = (pl.read_parquet(d / f"{split}_i2v.parquet") for d in (new, stored))
    both = np.isfinite(a["i2v_max"].to_numpy()) & np.isfinite(b["i2v_max"].to_numpy())
    cover = [float(np.isfinite(x["i2v_max"].to_numpy()).mean()) for x in (a, b)]
    corr = {c: float(np.corrcoef(a[c].to_numpy()[both], b[c].to_numpy()[both])[0, 1]) for c in ("i2v_max", "i2v_mean", "i2v_recent")}
    print(f"{split}: candidates with a vector {cover[0]:.3f} (stored {cover[1]:.3f}); correlation with the stored model "
          + ", ".join(f"{c[4:]} {v:.3f}" for c, v in corr.items()))
