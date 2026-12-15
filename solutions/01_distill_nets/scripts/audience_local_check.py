"""Local audience signals on the FULL corpus (research, 2026-11-13). For a candidate, its audience = corpus users whose
history (latest feed per user and split) holds the item, the feed's own user excluded (no self signal, so no label leak
on train feeds either). Per candidate of the eval split, on the same rows:
  mean  cos(user, unit mean of the audience)        (= the current audience view)
  max   max over the audience of cos(user, v)        (the closest single user who interacted)
  top3  mean of the 3 largest cos(user, v)
  lse   tau * log mean exp(cos(user, v) / tau) + 1, tau 0.05
Audiences longer than CAP users are randomly subsampled (CAP 1000) for max / top3 / lse. Prints the within-feed AUC per
audience size and saves the four signals + audience size to <out>.npz.

    python -I scripts/audience_local_check.py data/compact/val runs/aud_local_val.npz data/compact/train_000_063 ... data/compact/val
"""
import sys
import time

import numpy as np

from avito.io import Split

CAP, TAU = 1000, 0.05


def latest_feed_per_user(split: Split) -> np.ndarray:
    user, ts = np.asarray(split.user_id), np.asarray(split.timestamp)
    order = np.lexsort((ts, user))
    last = np.r_[user[order][1:] != user[order][:-1], True]
    keep = np.zeros(len(user), dtype=bool)
    keep[order[last]] = True
    keep |= user == 0
    return np.flatnonzero(keep)


def unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)


def within_feed_auc(score: np.ndarray, target: np.ndarray, feed: np.ndarray, mask: np.ndarray) -> float:
    f, s, y = feed[mask], score[mask], target[mask].astype(np.int64)
    if not len(f):
        return float("nan")
    order = np.lexsort((s, f)); f, y = f[order], y[order]
    start = np.r_[0, np.flatnonzero(np.diff(f)) + 1]
    grp = np.repeat(np.arange(len(start)), np.diff(np.r_[start, len(f)]))
    rank = np.arange(len(f)) - start[grp] + 1
    n_pos = np.bincount(grp, y); n_neg = np.bincount(grp) - n_pos
    above = np.bincount(grp, rank * y) - n_pos * (n_pos + 1) / 2
    pairs = n_pos * n_neg; used = pairs > 0
    return float(above[used].sum() / pairs[used].sum()) if used.any() else float("nan")


def main(eval_path: str, out: str, corpus: list[str]) -> None:
    t0 = time.time()
    rng = np.random.default_rng(0)
    ev = Split(eval_path)
    off = np.asarray(ev.cand_off); n_feeds = len(off) - 1
    item = np.asarray(ev.cand_item).astype(np.int64); target = np.asarray(ev.cand_target)
    feed = np.repeat(np.arange(n_feeds), np.diff(off))
    vu = unit(ev.user_emb); vid = np.asarray(ev.user_id).astype(np.int64)
    keys = np.unique(item[item > 0])
    cu, cid, e_item, e_user = [], [], [], []
    base = 0
    for path in corpus:
        s = Split(path)
        feeds = latest_feed_per_user(s)
        ho = np.asarray(s.hist_off); hi = np.asarray(s.hist_item)
        lengths = ho[feeds + 1] - ho[feeds]
        seg = np.repeat(np.arange(len(feeds)), lengths)
        idx = ho[feeds][seg] + (np.arange(int(lengths.sum())) - np.repeat(np.cumsum(lengths) - lengths, lengths))
        events = hi[idx].astype(np.int64)
        pos = np.minimum(np.searchsorted(keys, events), len(keys) - 1); hit = (keys[pos] == events) & (events > 0)
        e_item.append(pos[hit]); e_user.append(base + seg[hit])
        cu.append(unit(np.asarray(s.user_emb)[feeds]).astype(np.float16)); cid.append(np.asarray(s.user_id)[feeds].astype(np.int64))
        base += len(feeds)
        print(f"{s.path.name}: users {len(feeds)}, events on eval candidate items {int(hit.sum())}, {(time.time() - t0) / 60:.1f} min", flush=True)
    CU = np.concatenate(cu); CID = np.concatenate(cid)
    ei = np.concatenate(e_item); eu = np.concatenate(e_user)
    order = np.lexsort((eu, ei)); ei, eu = ei[order], eu[order]
    first = np.r_[True, (np.diff(ei) != 0) | (np.diff(eu) != 0)]
    ei, eu = ei[first], eu[first]
    # cap long audiences: random subsample of CAP users per item (for max / top3 / lse); the mean uses all
    sums = np.zeros((len(keys), CU.shape[1]), np.float32)
    st = np.r_[0, np.flatnonzero(np.diff(ei)) + 1]
    for a in range(0, len(st), 200_000):
        b = st[a:a + 201_000] if a + 200_000 < len(st) else np.r_[st[a:], len(ei)]
        lo, hi_ = b[0], b[-1]
        part_i, part_u = ei[lo:hi_], eu[lo:hi_]
        s2 = np.r_[0, np.flatnonzero(np.diff(part_i)) + 1]
        sums[part_i[s2]] += np.add.reduceat(CU[part_u].astype(np.float32), s2, axis=0)
    size_all = np.bincount(ei, minlength=len(keys))
    rnd = rng.random(len(ei))
    keep = rnd < np.minimum(1.0, CAP / np.maximum(size_all[ei], 1))
    ci, cu_ = ei[keep], eu[keep]
    post = np.r_[0, np.cumsum(np.bincount(ci, minlength=len(keys)))]
    print(f"corpus users {len(CU)}, (item, user) pairs {len(ei)}, capped {len(ci)}, {(time.time() - t0) / 60:.1f} min", flush=True)
    cp = np.minimum(np.searchsorted(keys, item), len(keys) - 1)
    known = (keys[cp] == item) & (item > 0)
    size = np.where(known, post[cp + 1] - post[cp], 0)
    sig = {name: np.full(len(item), np.nan) for name in ("mean", "max", "top3", "lse")}
    n_other = np.zeros(len(item), np.int64)
    mean_vec_ok = known & (size_all[cp] > 0)
    for a in range(0, len(item), 200_000):
        r = np.arange(a, min(a + 200_000, len(item)))
        sv = sums[cp[r]]
        nrm = np.linalg.norm(sv, axis=1)
        sig["mean"][r] = np.where(mean_vec_ok[r] & (nrm > 0), (sv * vu[feed[r]]).sum(1) / np.maximum(nrm, 1e-6), np.nan)
    rows = np.flatnonzero(size > 0)
    a = 0
    while a < len(rows):
        b, tot = a, 0
        while b < len(rows) and tot < 2_000_000:
            tot += size[rows[b]]; b += 1
        part = rows[a:b]; lens = size[part]
        rep = np.repeat(np.arange(len(part)), lens)
        users = cu_[post[cp[part]][rep] + (np.arange(int(lens.sum())) - np.repeat(np.cumsum(lens) - lens, lens))]
        f = feed[part][rep]
        cos = (CU[users].astype(np.float32) * vu[f]).sum(1).astype(np.float64)
        valid = ~((CID[users] == vid[f]) & (vid[f] != 0))
        cnt = np.bincount(rep, valid, len(part))
        mx = np.full(len(part), np.nan); np.fmax.at(mx, rep[valid], cos[valid]); sig["max"][part] = mx
        e = np.where(valid, np.exp((cos - 1.0) / TAU), 0.0)
        sig["lse"][part] = np.where(cnt > 0, 1.0 + TAU * np.log(np.maximum(np.bincount(rep, e, len(part)) / np.maximum(cnt, 1), 1e-300)), np.nan)
        o = np.lexsort((-np.where(valid, cos, -9.0), rep)); r_s = rep[o]; c_s = np.where(valid, cos, np.nan)[o]
        fst = np.r_[0, np.flatnonzero(np.diff(r_s)) + 1]
        rank = np.arange(len(r_s)) - np.repeat(fst, np.diff(np.r_[fst, len(r_s)]))
        t3 = (rank < 3) & ~np.isnan(c_s)
        k3 = np.bincount(r_s[t3], minlength=len(part))
        sig["top3"][part] = np.where(k3 > 0, np.bincount(r_s[t3], c_s[t3], len(part)) / np.maximum(k3, 1), np.nan)
        n_other[part] = cnt.astype(np.int64)
        a = b
    print(f"signals done, {(time.time() - t0) / 60:.1f} min", flush=True)
    for lo, hi_ in ((1, 4), (5, 9), (10, 49), (50, 10 ** 9), (1, 10 ** 9)):
        m = (n_other >= lo) & (n_other <= hi_) & ~np.isnan(sig["mean"])
        res = {k: within_feed_auc(np.nan_to_num(v, nan=-2.0), target, feed, m) for k, v in sig.items()}
        print(f"audience {lo}-{hi_ if hi_ < 10 ** 9 else 'inf'} ({m.mean():.4f} of candidates): AUC " + "  ".join(f"{k} {v:.4f}" for k, v in res.items()), flush=True)
    np.savez(out, size=size_all[cp] * known, n_other=n_other, **{k: v.astype(np.float32) for k, v in sig.items()})
    print(f"saved {out}, {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
