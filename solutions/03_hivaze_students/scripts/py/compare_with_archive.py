"""Compare a run of this solution with the part 1 archive: the val / test inputs value by value, the test predictions inside every feed.
    $AVITO_WORK/hivaze/.venv/bin/python -I scripts/py/compare_with_archive.py --work $AVITO_WORK --archive PART1_DIR"""
import argparse
from pathlib import Path

import numpy as np
import polars as pl

ap = argparse.ArgumentParser()
ap.add_argument("--work", type=Path, required=True)
ap.add_argument("--archive", type=Path, required=True)
args = ap.parse_args()
ref, art = args.archive / "third_party/hivaze_artifacts", args.work / "hivaze/artifacts"
pairs = [(p, args.archive / d / p.name) for d in ("xfeat_f5r", "xfeat_f5n") for p in sorted((args.work / d).glob("*_x.npy")) if not p.name.startswith("train")]
for part in ("data/flat", "feature_cache"):
    pairs += [(p, ref / part / s / p.name) for s in ("val", "test") for p in sorted((art / part / s).glob("*.npy"))]
same, missing = 0, []
for mine, theirs in pairs:
    if not theirs.exists():
        missing.append(theirs.name)
        continue
    a, b = np.load(mine, mmap_mode="r"), np.load(theirs, mmap_mode="r")
    if a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b, equal_nan=a.dtype.kind == "f"):
        same += 1
    else:
        gap = np.nanmax(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64))) if a.shape == b.shape else "shape"
        print(f"DIFFERS {mine.parent.name}/{mine.name}: max |difference| {gap}")
print(f"inputs of val and test: {len(pairs)} arrays, {same} bit for bit equal, {len(missing)} not in the archive {missing[:5]}")
for mine in sorted((args.work / "predictions").glob("hz_*/*_test.parquet")):
    theirs = args.archive / "runs" / mine.parent.name / mine.name
    if theirs.exists():
        t = pl.read_parquet(mine).join(pl.read_parquet(theirs).rename({"score": "ref"}), on=["feed_id", "item_id"])
        g = t.group_by("feed_id").agg(pl.corr("score", "ref").alias("c"), (pl.col("score").arg_max() == pl.col("ref").arg_max()).alias("top"))
        print(f"{mine.parent.name}/{mine.name}: {len(t):,} rows, mean correlation in the feed {g['c'].drop_nans().mean():.4f}, same first item {100 * g['top'].mean():.1f} % of feeds")
