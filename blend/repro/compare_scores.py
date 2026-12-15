"""Compare two score files of one split: .npy (one float per candidate row) or .parquet with a `score` column.

Rows of an .npy file follow data/compact/<split> (feeds by cand_off.npy).  A .parquet file brings its own feeds (`feed_id`, rows of a
feed together, as the open solution writes them); then --split is not needed.
Prints: identical or not, the largest absolute difference, the within-feed correlation (mean over feeds with more than one candidate,
and its minimum), the share of feeds whose first place differs.  Used for level 2: a prediction re-computed from saved weights
against the one in the package.

    .venv/bin/python -I repro/compare_scores.py repro_out/level2/nn-3707-snap/test_scores.npy runs/remote/nn-3707/test_scores_snap.npy --split test
    .venv/bin/python -I repro/compare_scores.py repro_out/hz/predictions/nn_hz_s961_pol_trainonly_test.npy runs/hz_hstale/hz_s961_pol_test.parquet
"""
import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("a", help="first file, .npy or .parquet")
parser.add_argument("b", help="second file, .npy or .parquet")
parser.add_argument("--split", choices=["val", "test"], help="feeds from data/compact/<split>; needed when both files are .npy")
args = parser.parse_args()


def load(path):
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq
        table = pq.read_table(path, columns=["feed_id", "score"])
        return table["score"].to_numpy(), table["feed_id"].to_numpy()
    return np.load(path), None


a, feeds_a = load(args.a)
b, feeds_b = load(args.b)
if a.ndim != 1 or a.shape != b.shape:
    raise SystemExit(f"shape mismatch: {a.shape} and {b.shape}")
feed_ids = feeds_a if feeds_a is not None else feeds_b
if feed_ids is not None:
    if feeds_a is not None and feeds_b is not None and not np.array_equal(feeds_a, feeds_b):
        raise SystemExit("the two parquet files list their rows in different orders")
    starts = np.flatnonzero(np.r_[True, feed_ids[1:] != feed_ids[:-1]])
    if len(starts) != len(np.unique(feed_ids)):
        raise SystemExit("rows of a feed are not together in the parquet file")
    offsets = np.r_[starts, len(feed_ids)].astype(np.int64)
elif args.split:
    offsets = np.load(ROOT / f"data/compact/{args.split}/cand_off.npy").astype(np.int64)
else:
    raise SystemExit("two .npy files: give --split val or --split test")
if offsets[-1] != len(a):
    raise SystemExit(f"{len(a)} rows, the feeds cover {offsets[-1]}")
n_feeds = len(offsets) - 1
sizes = np.diff(offsets)
feed = np.repeat(np.arange(n_feeds), sizes)


def within_feed_z(x):
    x = x.astype(np.float64)
    centred = x - (np.bincount(feed, x, n_feeds) / sizes)[feed]
    return centred / (np.sqrt(np.bincount(feed, centred * centred, n_feeds) / sizes)[feed] + 1e-9)


corr = np.bincount(feed, within_feed_z(a) * within_feed_z(b), n_feeds) / sizes
several = sizes > 1


def first_place(x):
    return np.lexsort((-x.astype(np.float64), feed))[offsets[:-1]]


changed = first_place(a) != first_place(b)
diff = np.abs(a.astype(np.float64) - b.astype(np.float64)).max()
print(f"rows {len(a)}, feeds {n_feeds}: identical {bool(np.array_equal(a, b))}, max|diff| {diff:.3g}; within-feed correlation "
      f"{corr[several].mean():.6f} (minimum {corr[several].min():.6f}); first place differs in {changed.mean() * 100:.2f} % of feeds")
