"""Audience vectors below the min-count of 5: how many val candidates would get one, and does a small audience still rank?
For the val candidate items only (no full model is written), accumulates the unit user embedding of every corpus feed
whose history holds the item (corpus as scripts/build_audience.py: the latest feed per user and split, anonymous feeds
each once), then reports per audience-size bucket (0, 1, 2, 3-4, 5-9, 10-49, 50+): share of candidates, share of
positives, contact rate and the within-feed AUC of cos(user, audience) among the candidates of the bucket. Run once with
the full corpus (train + val + test) and once with train only (no look-ahead for val).

    python -I scripts/audience_coverage_check.py data/compact/val full data/compact/train_000_063 ... data/compact/test
"""
import os
import sys
import time

import numpy as np

from avito.io import Split

BUCKETS = [(0, 0), (1, 1), (2, 2), (3, 4), (5, 9), (10, 49), (50, 10 ** 12)]


def latest_feed_per_user(split: Split) -> np.ndarray:
    user, ts = np.asarray(split.user_id), np.asarray(split.timestamp)
    order = np.lexsort((ts, user))
    last = np.r_[user[order][1:] != user[order][:-1], True]
    keep = np.zeros(len(user), dtype=bool)
    keep[order[last]] = True
    keep |= user == 0
    return np.flatnonzero(keep)


def within_feed_auc(score: np.ndarray, target: np.ndarray, feed: np.ndarray, mask: np.ndarray) -> tuple[float, int]:
    f, s, y = feed[mask], score[mask], target[mask].astype(np.int64)
    if len(f) == 0:
        return float("nan"), 0
    order = np.lexsort((s, f))
    f, y = f[order], y[order]
    start = np.r_[0, np.flatnonzero(np.diff(f)) + 1]
    grp = np.repeat(np.arange(len(start)), np.diff(np.r_[start, len(f)]))
    rank = np.arange(len(f)) - start[grp] + 1
    n_pos = np.bincount(grp, y)
    n_neg = np.bincount(grp) - n_pos
    above = np.bincount(grp, rank * y) - n_pos * (n_pos + 1) / 2
    pairs = n_pos * n_neg
    used = pairs > 0
    return (float(above[used].sum() / pairs[used].sum()) if used.any() else float("nan")), int(pairs[used].sum())


def main(val_path: str, label: str, corpus: list[str]) -> None:
    started = time.time()
    val = Split(val_path)
    off = np.asarray(val.cand_off)
    item = np.asarray(val.cand_item).astype(np.int64)
    target = np.asarray(val.cand_target)
    feed = np.repeat(np.arange(len(off) - 1), np.diff(off))
    users = np.asarray(val.user_emb, dtype=np.float32)
    users /= np.maximum(np.linalg.norm(users, axis=1, keepdims=True), 1e-6)
    keys = np.unique(item[item > 0])
    sums = np.zeros((len(keys), users.shape[1]), dtype=np.float32)
    counts = np.zeros(len(keys), dtype=np.int64)
    shown = None  # env DROP_SHOWN=1: the build_audience.py --drop-shown corpus (no user's events on items shown to them)
    if os.environ.get("DROP_SHOWN") == "1":
        parts = []
        for path in corpus:
            s = Split(path)
            c_user = np.repeat(np.asarray(s.user_id).astype(np.int64), np.diff(np.asarray(s.cand_off)))
            named = c_user != 0
            parts.append(np.unique((c_user[named] << 32) | np.asarray(s.cand_item).astype(np.int64)[named]))
        shown = np.unique(np.concatenate(parts)); del parts
    for path in corpus:
        split = Split(path)
        hist_off = np.asarray(split.hist_off)
        feeds = latest_feed_per_user(split)
        lengths = hist_off[feeds + 1] - hist_off[feeds]
        seg = np.repeat(np.arange(len(feeds)), lengths)
        idx = hist_off[feeds][seg] + (np.arange(int(lengths.sum())) - np.repeat(np.cumsum(lengths) - lengths, lengths))
        events = np.asarray(split.hist_item)[idx].astype(np.int64)
        pos = np.minimum(np.searchsorted(keys, events), len(keys) - 1)
        hit = (keys[pos] == events) & (events > 0)
        if shown is not None:
            uid = np.asarray(split.user_id).astype(np.int64)[feeds][seg]
            k = (uid << 32) | events
            hit &= ~((uid != 0) & (shown[np.minimum(np.searchsorted(shown, k), len(shown) - 1)] == k))
        pos, seg = pos[hit], seg[hit]
        u = np.asarray(split.user_emb, dtype=np.float32)[feeds]
        u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-6)
        order = np.argsort(pos, kind="stable")
        pos, seg = pos[order], seg[order]
        if len(pos):
            starts = np.r_[0, np.flatnonzero(np.diff(pos)) + 1]
            sums[pos[starts]] += np.add.reduceat(u[seg], starts, axis=0)
            counts += np.bincount(pos, minlength=len(keys))
        print(f"{label} {split.path.name}: feeds {len(feeds)}, events {int(lengths.sum())}, on val candidate items {int(hit.sum())}, "
              f"{(time.time() - started) / 60:.1f} min", flush=True)
    cand_pos = np.minimum(np.searchsorted(keys, item), len(keys) - 1)
    known = (keys[cand_pos] == item) & (item > 0)
    n = np.where(known, counts[cand_pos], 0)
    vec = sums[cand_pos]
    vec /= np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-6)
    score = (vec * users[feed]).sum(1).astype(np.float64)
    print(f"{label}: val candidates {len(item)}, positives {int(target.sum())}", flush=True)
    for lo, hi in BUCKETS:
        m = (n >= lo) & (n <= hi)
        auc, pairs = within_feed_auc(score, target, feed, m) if lo > 0 else (float("nan"), 0)
        print(f"{label} audience {lo}-{hi if hi < 10 ** 12 else 'inf'}: candidates {m.mean():.4f}, positives {target[m].sum() / max(target.sum(), 1):.4f}, "
              f"contact rate {target[m].mean() if m.any() else float('nan'):.4f}, AUC {auc:.4f} ({pairs} pairs)", flush=True)
    for lo in (1, 2, 3, 5):
        m = n >= lo
        auc, pairs = within_feed_auc(score, target, feed, m)
        print(f"{label} audience >= {lo}: candidates {m.mean():.4f}, AUC {auc:.4f} ({pairs} pairs)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
