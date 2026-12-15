"""night_read (28.11 morning): H5 (mixed-teacher hivaze students) and s83 (our recipe without position terms) on val + test.
    flock runs/agents/heavy.lock nice -n 10 .venv/bin/python -I runs/agents/main/session_1128/night_read.py
Val: scored-like feeds (last feed per user), our metric. Test: within-feed correlations on scored feeds.
"""
import sys
import numpy as np
import polars as pl
ROOT = "/work/avito_ml_cup"
sys.path.insert(0, f"{ROOT}/src")
from avito.metric import ndcg_per_feed  # noqa: E402


class Split:
    def __init__(self, split):
        base = f"{ROOT}/data/compact/{split}"
        self.off = np.load(f"{base}/cand_off.npy").astype(np.int64)
        self.sizes = np.diff(self.off); self.n = len(self.sizes); self.feed = np.repeat(np.arange(self.n), self.sizes)
        self.key = (np.repeat(np.load(f"{base}/feed_id.npy").astype(np.int64), self.sizes) << 32) | np.load(f"{base}/cand_item.npy").astype(np.int64)
        stamp, user = np.load(f"{base}/timestamp.npy").astype(np.int64), np.load(f"{base}/user_id.npy").astype(np.int64)
        order = np.lexsort((stamp, user)); last = np.zeros(len(user), bool)
        last[order] = np.r_[user[order][1:] != user[order][:-1], True]
        self.scored = (user != 0) & last
        self.y = np.load(f"{base}/cand_target.npy").astype(np.float64) if split == "val" else None

    def z(self, x):
        x = np.asarray(x, np.float64); c = x - (np.bincount(self.feed, x, self.n) / self.sizes)[self.feed]
        return c / (np.sqrt(np.bincount(self.feed, c * c, self.n) / self.sizes)[self.feed] + 1e-9)

    def pq(self, path):
        t = pl.read_parquet(path, columns=["feed_id", "item_id", "score"])
        k = (t["feed_id"].to_numpy().astype(np.int64) << 32) | t["item_id"].to_numpy().astype(np.int64)
        s = t["score"].to_numpy().astype(np.float64)
        if np.array_equal(k, self.key):
            return self.z(s)
        a, b = np.argsort(self.key, kind="stable"), np.argsort(k, kind="stable")
        assert np.array_equal(self.key[a], k[b]), path
        out = np.empty(len(s)); out[a] = s[b]
        return self.z(out)

    def npy(self, path):
        return self.z(np.load(path))

    def corr(self, a, b):
        return float((np.bincount(self.feed, a * b, self.n) / self.sizes)[self.scored].mean())

    def nd(self, s):
        return ndcg_per_feed(self.off, self.y, s)


va, te = Split("val"), Split("test")
R = f"{ROOT}/runs"
mean = lambda sp, xs, w=None: sp.z(np.average(np.stack(xs), axis=0, weights=w))
def both(fn):
    return {s: fn(sp, s) for s, sp in (("val", va), ("test", te))}
