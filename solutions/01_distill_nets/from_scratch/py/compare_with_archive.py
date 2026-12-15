"""The rebuilt features and predictions of solution 1 against the files of the archive. Features of val and test must be equal or nearly equal (the exposure
columns and the terms depend on train, in the trial on an eighth of it); networks trained again give close, not equal, scores."""
import argparse
from pathlib import Path

import numpy as np
import polars as pl

ap = argparse.ArgumentParser()
ap.add_argument("--work", type=Path, required=True)
ap.add_argument("--part1", type=Path, required=True)
args = ap.parse_args()
new, old = args.work / "for_blend", args.part1


def arrays(path: Path):
    if path.suffix == ".npy":
        return {"": np.load(path, mmap_mode="r")}
    if path.suffix == ".npz":
        with np.load(path) as z:
            return {k: z[k] for k in z.files}
    frame = pl.read_parquet(path)
    return {c: frame[c].to_numpy() for c in frame.columns}


def compare(a: Path, b: Path) -> str:
    x, y = arrays(a), arrays(b)
    if set(x) != set(y) or any(x[k].shape != y[k].shape for k in x):
        return f"DIFFERENT shapes {({k: v.shape for k, v in x.items()})} and {({k: v.shape for k, v in y.items()})}"
    worst, other = 0.0, 0
    for k in x:
        p, q = np.asarray(x[k]), np.asarray(y[k])
        if p.dtype.kind == "f":
            same = (p == q) | (np.isnan(p) & np.isnan(q))
            if not same.all():
                d = np.abs(np.nan_to_num(p[~same].astype(np.float64)) - np.nan_to_num(q[~same].astype(np.float64))); worst = max(worst, float(d.max())); other += int((~same).sum())
        else:
            other += int((p != q).sum())
    return "equal" if other == 0 else f"{other / sum(v.size for v in x.values()) * 100:.3f} % of the values differ, largest difference {worst:.2g}"


print("== features of val and test")
files = [p.relative_to(old) for d in ("data/compact/val", "data/compact/test", "data/features", "data/features_chg16", "data/features_views16", "data/features_fp", "data/features_exposure")
         for p in sorted((old / d).iterdir()) if p.suffix in (".npy", ".parquet")]
for f in files:
    print(f"{f}: {compare(new / f, old / f) if (new / f).exists() else 'MISSING'}")
for f in [Path(x) / f"{s}{e}" for x, e in (("xfeat_f5r", "_x.npy"), ("xfeat_f5n", "_x.npy"), ("runs/multi_clean_tables", "_i2v.npz")) for s in ("val", "test")]:
    if (old / f).exists():
        print(f"{f}: {compare(args.work / f, old / f)}")

print("== predictions of test: correlation inside the feed, share of feeds with another first place")
off = np.load(old / "data/compact/test/cand_off.npy").astype(np.int64); cnt = np.diff(off); feed = np.repeat(np.arange(len(cnt)), cnt)


def z(x):
    x = x.astype(np.float64); c = x - (np.bincount(feed, x) / cnt)[feed]
    return c / (np.sqrt(np.bincount(feed, c * c) / cnt)[feed] + 1e-9)


for p in sorted((new / "runs").rglob("test_scores*.npy")) + sorted((new / "runs/proposals/d15t/out").glob("*_test.npy")):
    ref = old / p.relative_to(new)
    if not ref.exists():
        print(p.relative_to(new), "not in the archive"); continue
    a, b = z(np.load(p)), z(np.load(ref)); first = lambda s: np.lexsort((-s, feed))[off[:-1]]
    print(f"{p.relative_to(new)}: {np.mean(np.bincount(feed, a * b) / cnt):.4f}, {np.mean(first(a) != first(b)) * 100:.1f} %")
