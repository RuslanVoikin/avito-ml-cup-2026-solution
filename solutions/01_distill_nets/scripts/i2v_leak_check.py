"""Does item2vec carry the same train-feed self-leak as the audience vectors? item2vec is trained on the latest history per
user and split, so a user's later interactions with items shown to them sit in the same sentence as their earlier history
-> on TRAIN feeds (not the user's latest) the candidate may look close to the user's history, most for rare items. Within
-feed AUC of cos(mean of the history's unit item2vec vectors, candidate's) per candidate frequency (corpus events of the
item; corpus = latest feed per user and split over the given corpus splits), for one eval split; run for val and a train
chunk and compare.

    python -I scripts/i2v_leak_check.py runs/i2v_model data/compact/val data/compact/train_000_063 ... data/compact/test
"""
import sys
import time

import numpy as np

from avito.io import Split

sys.path.insert(0, "scripts")
from audience_local_check import latest_feed_per_user, within_feed_auc  # noqa: E402


def main(model: str, eval_path: str, corpus: list[str]) -> None:
    t0 = time.time()
    keys, vec = np.load(f"{model}/items.npy"), np.load(f"{model}/vectors.npy", mmap_mode="r")
    ev = Split(eval_path)
    off = np.asarray(ev.cand_off); n_feeds = len(off) - 1
    item = np.asarray(ev.cand_item).astype(np.int64); target = np.asarray(ev.cand_target)
    feed = np.repeat(np.arange(n_feeds), np.diff(off))
    ck = np.unique(item[item > 0]); counts = np.zeros(len(ck), np.int64)
    for path in corpus:
        s = Split(path)
        feeds = latest_feed_per_user(s)
        ho = np.asarray(s.hist_off); hi = np.asarray(s.hist_item)
        lengths = ho[feeds + 1] - ho[feeds]
        seg = np.repeat(np.arange(len(feeds)), lengths)
        idx = ho[feeds][seg] + (np.arange(int(lengths.sum())) - np.repeat(np.cumsum(lengths) - lengths, lengths))
        e = hi[idx].astype(np.int64)
        p = np.minimum(np.searchsorted(ck, e), len(ck) - 1); h = (ck[p] == e) & (e > 0)
        counts += np.bincount(p[h], minlength=len(ck))
    cpos = np.minimum(np.searchsorted(ck, item), len(ck) - 1)
    n = np.where((ck[cpos] == item) & (item > 0), counts[cpos], 0)
    # history profile per eval feed: mean of unit item2vec vectors of its history items that have one
    ho = np.asarray(ev.hist_off); hi = np.asarray(ev.hist_item).astype(np.int64)
    hp = np.minimum(np.searchsorted(keys, hi), len(keys) - 1); hok = (keys[hp] == hi) & (hi > 0)
    hfeed = np.repeat(np.arange(n_feeds), np.diff(ho))
    prof = np.zeros((n_feeds, vec.shape[1]), np.float32)
    rows = np.flatnonzero(hok)
    for a in range(0, len(rows), 5_000_000):
        part = rows[a:a + 5_000_000]
        v = np.asarray(vec[hp[part]], dtype=np.float32); v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)
        f = hfeed[part]; o = np.argsort(f, kind="stable"); f, v = f[o], v[o]
        st = np.r_[0, np.flatnonzero(np.diff(f)) + 1]
        prof[f[st]] += np.add.reduceat(v, st, axis=0)
    prof /= np.maximum(np.linalg.norm(prof, axis=1, keepdims=True), 1e-6)
    cp = np.minimum(np.searchsorted(keys, item), len(keys) - 1); cok = (keys[cp] == item) & (item > 0)
    score = np.full(len(item), np.nan)
    rows = np.flatnonzero(cok)
    for a in range(0, len(rows), 2_000_000):
        part = rows[a:a + 2_000_000]
        v = np.asarray(vec[cp[part]], dtype=np.float32); v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)
        score[part] = (v * prof[feed[part]]).sum(1)
    print(f"{ev.path.name}: candidates {len(item)}, with an item2vec vector {cok.mean():.4f}, {(time.time() - t0) / 60:.1f} min", flush=True)
    for lo, hi_ in ((5, 9), (10, 19), (20, 49), (50, 199), (200, 10 ** 12), (5, 10 ** 12)):
        m = cok & (n >= lo) & (n <= hi_)
        print(f"{ev.path.name} item events {lo}-{hi_ if hi_ < 10 ** 12 else 'inf'}: candidates {m.mean():.4f}, AUC {within_feed_auc(np.nan_to_num(score), target, feed, m):.4f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
