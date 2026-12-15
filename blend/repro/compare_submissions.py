"""Compare two submission files (feed_id, item_id, score): are they the same ranking?

    python -I repro/compare_submissions.py A.parquet B.parquet

Prints: identical bytes / identical scores / identical order inside every feed; otherwise the within-feed correlation and
the share of feeds whose first place or whole order differs (all feeds, and the scored ones = the last feed of every named user).
Needs data/compact/test/{cand_off,feed_id,cand_item,timestamp,user_id}.npy for the feed geometry.
"""
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(os.environ.get("AVITO_ROOT") or Path(__file__).resolve().parents[1])
if len(sys.argv) != 3:
    sys.exit(__doc__)
base = ROOT / "data/compact/test"
off = np.load(base / "cand_off.npy").astype(np.int64); sizes = np.diff(off); n = len(sizes); feed = np.repeat(np.arange(n), sizes)
key = (np.repeat(np.load(base / "feed_id.npy").astype(np.int64), sizes) << 32) | np.load(base / "cand_item.npy").astype(np.int64)
stamp, user = np.load(base / "timestamp.npy").astype(np.int64), np.load(base / "user_id.npy").astype(np.int64)
order = np.lexsort((stamp, user)); last = np.zeros(n, bool); last[order] = np.r_[user[order][1:] != user[order][:-1], True]
scored = (user != 0) & last


def read(path):
    t = pl.read_parquet(path, columns=["feed_id", "item_id", "score"])
    k = (t["feed_id"].to_numpy().astype(np.int64) << 32) | t["item_id"].to_numpy().astype(np.int64)
    s = t["score"].to_numpy()
    if len(k) != len(key):
        sys.exit(f"{path}: {len(k)} rows, the test split has {len(key)}")
    if np.array_equal(k, key):
        return s
    a, b = np.argsort(key, kind="stable"), np.argsort(k, kind="stable")
    if not np.array_equal(key[a], k[b]):
        sys.exit(f"{path}: keys differ from the test split")
    out = np.empty(len(s), s.dtype); out[a] = s[b]
    return out


def rank(s):
    o = np.lexsort((np.arange(len(s)), s.astype(np.float64), feed)); r = np.empty(len(s), np.int64); r[o] = np.arange(len(s)) - off[feed[o]]
    return r


def z(x):
    x = x.astype(np.float64); c = x - (np.bincount(feed, x, n) / sizes)[feed]
    return c / (np.sqrt(np.bincount(feed, c * c, n) / sizes)[feed] + 1e-9)


pa, pb = sys.argv[1], sys.argv[2]
md5 = lambda p: hashlib.md5(Path(p).read_bytes()).hexdigest()  # noqa: E731
print(f"A {pa}: md5 {md5(pa)}\nB {pb}: md5 {md5(pb)}")
if md5(pa) == md5(pb):
    print("RESULT: identical files"); sys.exit(0)
a, b = read(pa), read(pb)
if a.dtype == b.dtype and np.array_equal(a, b):
    print("RESULT: identical scores (the files differ only in the parquet encoding)"); sys.exit(0)
ra, rb = rank(a), rank(b)
if np.array_equal(ra, rb):
    print(f"RESULT: identical order inside every feed (scores differ, max |difference| {np.abs(a.astype(np.float64) - b.astype(np.float64)).max():.3g})"); sys.exit(0)
corr = np.bincount(feed, z(a) * z(b), n) / sizes
top_a, top_b = np.flatnonzero(ra == sizes[feed] - 1), np.flatnonzero(rb == sizes[feed] - 1)
first = top_a != top_b
whole = np.bincount(feed, ra != rb, n) > 0
print(f"RESULT: different rankings.  Within-feed correlation {corr.mean():.6f} (scored feeds {corr[scored].mean():.6f}); "
      f"first place differs in {first.mean() * 100:.2f} % of feeds (scored {first[scored].mean() * 100:.2f} %); "
      f"any position differs in {whole.mean() * 100:.2f} % of feeds (scored {whole[scored].mean() * 100:.2f} %)")
print(f"        feeds: {n} in the file, {int(scored.sum())} scored.  First place differs in {int(first.sum())} feeds, {int(first[scored].sum())} of them scored; "
      f"any position differs in {int(whole.sum())} feeds, {int(whole[scored].sum())} of them scored")
sys.exit(1)
