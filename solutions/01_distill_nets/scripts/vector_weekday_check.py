"""Is the item-vector advantage a weekday effect? Public = the weekend part of the test period (Sat - Sun 11:32 MSK), val
and private = weekdays, and blends with more vector students gained on val only. On TRAIN feeds (labels
known, all days of the week) this compares, per MSK day of week, the within-feed AUC of three candidate scores:
  aud   cos(user, audience vector of the candidate)            (vector view 1, runs/aud_model)
  i2v   cos(mean item2vec vector of the history, candidate's)  (vector view 2, runs/i2v_model)
  ucos  cos(user, content embedding of the candidate)          (the two-tower score, reference)
on the candidates covered by both vector models. If aud / i2v lose ground to ucos on Sat / Sun, the test shortfall of
vector students is a weekend effect and private (weekdays) should behave like val.

    python -I scripts/vector_weekday_check.py runs/aud_model runs/i2v_model data/compact/train_000_063 data/compact/train_256_319
"""
import sys
import time

import numpy as np

from avito.io import Split

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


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


def lookup(keys: np.ndarray, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pos = np.minimum(np.searchsorted(keys, ids), len(keys) - 1)
    return pos, (keys[pos] == ids) & (ids > 0)


def main(aud_dir: str, i2v_dir: str, splits: list[str]) -> None:
    started = time.time()
    aud_keys, aud_vec = np.load(f"{aud_dir}/items.npy"), np.load(f"{aud_dir}/vectors.npy", mmap_mode="r")
    i2v_keys, i2v_vec = np.load(f"{i2v_dir}/items.npy"), np.load(f"{i2v_dir}/vectors.npy", mmap_mode="r")
    parts = {name: [] for name in ("aud", "i2v", "ucos", "target", "feed", "day")}
    feed_base = 0
    for path in splits:
        split = Split(path)
        off = np.asarray(split.cand_off)
        n_feeds = len(off) - 1
        feed = np.repeat(np.arange(n_feeds), np.diff(off))
        item = np.asarray(split.cand_item).astype(np.int64)
        a_pos, a_ok = lookup(aud_keys, item)
        c_pos, c_ok = lookup(i2v_keys, item)
        rows = np.flatnonzero(a_ok & c_ok)
        users = np.asarray(split.user_emb, dtype=np.float32)
        users /= np.maximum(np.linalg.norm(users, axis=1, keepdims=True), 1e-6)
        # history profile in item2vec space: mean of the unit vectors of the history items that have one
        h_off = np.asarray(split.hist_off)
        h_pos, h_ok = lookup(i2v_keys, np.asarray(split.hist_item).astype(np.int64))
        h_feed = np.repeat(np.arange(n_feeds), np.diff(h_off))
        profile = np.zeros((n_feeds, i2v_vec.shape[1]), dtype=np.float32)
        hv_rows = np.flatnonzero(h_ok)
        for a in range(0, len(hv_rows), 5_000_000):
            part = hv_rows[a:a + 5_000_000]
            v = np.asarray(i2v_vec[h_pos[part]], dtype=np.float32)
            v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)
            _scatter_add(profile, h_feed[part], v)
        profile /= np.maximum(np.linalg.norm(profile, axis=1, keepdims=True), 1e-6)
        emb, inv = split.emb, np.asarray(split.emb_inv_norm, dtype=np.float32)
        cand_emb = np.asarray(split.cand_emb).astype(np.int64)
        aud_s, i2v_s, ucos_s = (np.empty(len(rows), np.float32) for _ in range(3))
        for a in range(0, len(rows), 2_000_000):
            part = rows[a:a + 2_000_000]
            f = feed[part]
            av = np.asarray(aud_vec[a_pos[part]], dtype=np.float32)
            aud_s[a:a + len(part)] = (av * users[f]).sum(1) / np.maximum(np.linalg.norm(av, axis=1), 1e-6)
            iv = np.asarray(i2v_vec[c_pos[part]], dtype=np.float32)
            i2v_s[a:a + len(part)] = (iv * profile[f]).sum(1) / np.maximum(np.linalg.norm(iv, axis=1), 1e-6)
            ev = np.asarray(emb[cand_emb[part]], dtype=np.float32) * inv[cand_emb[part]][:, None]
            ucos_s[a:a + len(part)] = (ev * users[f]).sum(1)
        ts = np.asarray(split.timestamp).astype(np.int64)
        day = ((ts + 3 * 3600) // 86400 + 3) % 7  # 1970-01-01 was a Thursday -> 0 = Monday, MSK = UTC + 3
        parts["aud"].append(aud_s); parts["i2v"].append(i2v_s); parts["ucos"].append(ucos_s)
        parts["target"].append(np.asarray(split.cand_target)[rows]); parts["feed"].append(feed[rows] + feed_base)
        parts["day"].append(day[feed[rows]])
        feed_base += n_feeds
        print(f"{split.path.name}: feeds {n_feeds}, covered candidates {len(rows)} of {len(item)}, {(time.time() - started) / 60:.1f} min", flush=True)
    data = {k: np.concatenate(v) for k, v in parts.items()}
    print("day   feeds-share   AUC aud    AUC i2v    AUC ucos   aud-ucos   i2v-ucos   pairs", flush=True)
    groups = [(DAYS[d], data["day"] == d) for d in range(7)] + [("Mon-Fri", data["day"] < 5), ("Sat-Sun", data["day"] >= 5)]
    for name, m in groups:
        aucs = {k: within_feed_auc(data[k].astype(np.float64), data["target"], data["feed"], m) for k in ("aud", "i2v", "ucos")}
        print(f"{name:7s} {m.mean():.4f}   {aucs['aud'][0]:.4f}   {aucs['i2v'][0]:.4f}   {aucs['ucos'][0]:.4f}   "
              f"{aucs['aud'][0] - aucs['ucos'][0]:+.4f}   {aucs['i2v'][0] - aucs['ucos'][0]:+.4f}   {aucs['ucos'][1]}", flush=True)


def _scatter_add(out: np.ndarray, index: np.ndarray, values: np.ndarray) -> None:
    order = np.argsort(index, kind="stable")
    index, values = index[order], values[order]
    starts = np.r_[0, np.flatnonzero(np.diff(index)) + 1]
    out[index[starts]] += np.add.reduceat(values, starts, axis=0)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
