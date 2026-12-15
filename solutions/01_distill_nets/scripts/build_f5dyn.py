"""f5 dynamics as NN INPUTS (train_nn.py --xfeat-dir layout): per candidate row, what the item's f5 counter does at its OTHER
appearances in a pool of logged feeds whose density matches the test period (2026-11-14).

f5 is Avito's conversion-like item counter (slides down between contacts, jumps up after one, refreshed every few hours), so
its value at LATER appearances of the item tells whether contacts happened after this impression. Until now this entered only
as a fixed post-hoc rule (scripts/apply_item_dynamics.py: up +0.2 / down -0.05 / frozen -0.45 / short-up +0.3).
As inputs the students can learn the full shape and its interactions (user affinity, category, item age).

Pools (the density must match, otherwise the students learn a sharper signal than test can give):
  val / test   all feeds of the same split (as the post-hoc layer; ~300 logged feeds per hour, 3-4 days)
  train        a deterministic share --train-pool-frac of all train feeds (~3.2 % of ~9,400 feeds per hour) and the same
               time window (--window-days) after / before the row
Columns (float16): 0 has a later appearance, 1 f5 up at the last later one, 2 down, 3 frozen (equal and >= 6 h later),
4 log1p(hours to the last later appearance) / 5, 5 short up (first appearance 15 min - 3 h later has a higher f5),
6 log1p(number of later appearances) / 3, 7 sign of (f5 now - f5 at the previous appearance) (0 if none),
8 clip(10 * (f5 at the last later appearance - f5 now), -1, 1).

    python -I scripts/build_f5dyn.py --out runs/f5dyn --val data/compact/val --test data/compact/test \
        --train data/compact/train_000_063 ... [--train-pool-frac 0.032] [--window-days 4]

v3 (2026-11-15): --horizon appends 5 columns: the time left until / since the end / start of the row's universe,
log1p(earlier appearances in it) / 3, log1p(hours to the NEXT / since the PREVIOUS appearance) / 5 (0 if none; quick
re-shows are a strong negative for cold rows: val CTR x0.39-0.46 within 1 h).
v2 (2026-11-15): --randp DIR = TEST-FAITHFUL train pool. The v1 pool (a share of ALL train feeds) kept the
later-appearance share at 0.30 vs test 0.18 because production feeds re-show popular items. With --randp the pool is the
RANDOMIZED train feeds only (runs/randp/<chunk>_randp.npy, P > --randp-thr), subsampled to --pool-per-day feeds per day (test:
28,595 / 4 = 7,149), and every row sees appearances only inside its --block-days block (like the 4-day test split: future up
to the block end, past from the block start). Box check: randomized train rows vs this pool later 0.180 / earlier 0.180 =
test 0.180 / 0.180 (production pool 0.236). Without --randp the output is identical to v1.
    python -I scripts/build_f5dyn.py --out DIR --train data/compact/train_* --randp runs/randp [--block-days 4]
"""
import argparse
import time
from pathlib import Path

import numpy as np
import polars as pl

SHIFT = 33  # timestamps fit in 33 bits
FROZEN_S, SHORT_FROM, SHORT_TO = 6 * 3600, 900, 3 * 3600


def rows_of(path: str):
    load = lambda name: np.load(f"{path}/{name}.npy", mmap_mode="r")
    off = np.asarray(load("cand_off")); item = np.asarray(load("cand_item")).astype(np.int64)
    f5 = np.asarray(load("cand_f"))[:, 4].astype(np.float32)
    t = np.repeat(np.asarray(load("timestamp")).astype(np.int64), np.diff(off))
    feed = np.repeat(np.arange(len(off) - 1), np.diff(off))
    return item, t, f5, feed


def hist_later(row_item, row_t, row_user, ev_feed, ev_item, ev_t, ev_user):
    """v3 --hist-later: per row, number of LATER universe feeds of OTHER users whose history holds the item (the sample's view
    of future popularity, as the post-hoc fp term; same-user later feeds are excluded — scored test feeds never have one)."""
    pair = np.unique(np.stack([ev_feed, ev_item], 1), axis=0)
    order = np.argsort(ev_feed, kind="stable"); fe = ev_feed[order]
    pos = np.searchsorted(fe, pair[:, 0]); pt_, pu = ev_t[order][pos], ev_user[order][pos]
    k = np.sort((pair[:, 1] << SHIFT) | pt_)
    lo = np.searchsorted(k, (row_item << SHIFT) | row_t, side="right"); hi = np.searchsorted(k, (row_item + 1) << SHIFT, side="left")
    cnt = (hi - lo).astype(np.int64)
    ev = pl.DataFrame({"u": pu, "i": pair[:, 1], "t": pt_}).filter(pl.col("u") > 0)
    rows = pl.DataFrame({"r": np.arange(len(row_item)), "u": row_user, "i": row_item, "t0": row_t}).filter(pl.col("u") > 0)
    same = rows.join(ev, on=["u", "i"]).filter(pl.col("t") > pl.col("t0")).group_by("r").len()
    if len(same):
        cnt[same["r"].to_numpy()] -= same["len"].to_numpy()
    return np.maximum(cnt, 0)


def split_events(path: str, feed_mask=None, feed_base: int = 0):
    """history events of a split (optionally only some feeds): global feed id, item, feed time, feed user"""
    load = lambda name: np.load(f"{path}/{name}.npy", mmap_mode="r")
    hoff = np.asarray(load("hist_off")).astype(np.int64); n = len(hoff) - 1; hfeed = np.repeat(np.arange(n), np.diff(hoff))
    ts = np.asarray(load("timestamp")).astype(np.int64); uid = np.asarray(load("user_id")).astype(np.int64)
    m = np.ones(len(hfeed), bool) if feed_mask is None else feed_mask[hfeed]
    f = hfeed[m]
    return f + feed_base, np.asarray(load("hist_item")).astype(np.int64)[m], ts[f], uid[f]


def horizon_cols(t, start, end, n_earlier, next_gap, prev_gap):
    """v3 --horizon: how much future / past the row's universe can show (test rows near the end of the 4-day split see little
    future; without these the students cannot tell 'disappeared' from 'the window ended'), plus log1p(earlier appearances)/3
    (repeated exposure without contacts is a negative signal: val cold rows with earlier appearances CTR x0.56-0.60)."""
    hours = lambda g: np.where(g >= 0, np.log1p(np.maximum(g, 0) / 3600.0) / 5.0, 0.0)
    return np.stack([np.log1p(np.maximum(end - t, 0) / 3600.0) / 5.0, np.log1p(np.maximum(t - start, 0) / 3600.0) / 5.0,
                     np.log1p(n_earlier) / 3.0, hours(next_gap), hours(prev_gap)], 1).astype(np.float16)


def features(item, t, f5, pool_item, pool_t, pool_f5, window):
    """Per row: dynamics of the item's f5 over the pool appearances strictly later (and earlier) within the window."""
    o = np.lexsort((pool_t, pool_item)); pk = (pool_item[o] << SHIFT) | pool_t[o]; pf = pool_f5[o]; pt = pool_t[o]
    base = item << SHIFT
    lo = np.searchsorted(pk, base | t, side="right")                       # first strictly later appearance
    hi = np.searchsorted(pk, base | np.minimum(t + window, (1 << SHIFT) - 1), side="right")
    cnt = hi - lo; has = cnt > 0; last = np.maximum(hi - 1, 0)
    d_last = np.where(has, pf[last] - f5, 0.0); gap = np.where(has, pt[last] - t, 0)
    s15 = np.searchsorted(pk, base | (t + SHORT_FROM), side="right"); ok15 = (s15 < hi) & has
    nxt = np.minimum(s15, len(pk) - 1)
    short_up = ok15 & (pt[nxt] - t <= SHORT_TO) & (pf[nxt] > f5)
    prev = np.searchsorted(pk, base | t, side="left") - 1; pv = np.maximum(prev, 0)
    first_in_window = np.searchsorted(pk, base | np.maximum(t - window, 0), side="left")
    n_earlier = np.maximum(prev + 1 - first_in_window, 0)                    # appearances strictly before t inside the window
    has_prev = (prev >= 0) & ((pk[pv] >> SHIFT) == item) & (pt[pv] >= t - window) & (pt[pv] < t)
    out = np.zeros((len(item), 9), np.float32)
    out[:, 0] = has; out[:, 1] = has & (d_last > 0); out[:, 2] = has & (d_last < 0)
    out[:, 3] = has & (d_last == 0) & (gap >= FROZEN_S)
    out[:, 4] = np.log1p(gap / 3600.0) / 5.0; out[:, 5] = short_up; out[:, 6] = np.log1p(cnt) / 3.0
    out[:, 7] = np.where(has_prev, np.sign(f5 - pf[pv]), 0.0); out[:, 8] = np.clip(10.0 * d_last, -1.0, 1.0)
    features.last_n_earlier = n_earlier   # v3 extras read these right after the call
    features.last_next_gap = np.where(has, pt[np.minimum(lo, len(pt) - 1)] - t, -1)   # first strictly later appearance (TalkingData-style)
    features.last_prev_gap = np.where(has_prev, t - pt[pv], -1)
    return out.astype(np.float16), {"later": float(has.mean()), "up": float(out[:, 1].mean()), "down": float(out[:, 2].mean()),
                                    "frozen": float(out[:, 3].mean()), "short_up": float(short_up.mean()), "prev": float(has_prev.mean())}


def train_randp(args, out: Path, t0: float) -> None:
    """v2: pool = randomized train feeds (P > thr) at test density; features inside fixed blocks of --block-days."""
    parts, rand_rows = [], []
    for path in args.train:
        item, t, f5, feed = rows_of(path)
        p = np.load(f"{args.randp}/{Path(path).name}_randp.npy")
        assert len(p) == int(feed.max()) + 1, (path, len(p), int(feed.max()) + 1)
        parts.append((item, t, f5, feed)); rand_rows.append((p > args.randp_thr)[feed])
    t_min = min(int(x[1].min()) for x in parts); t_max = max(int(x[1].max()) for x in parts)
    span_days = (t_max - t_min) / 86400.0
    n_rand_feeds = sum(int(((np.load(f"{args.randp}/{Path(path).name}_randp.npy")) > args.randp_thr).sum()) for path in args.train)
    keep_frac = min(1.0, args.pool_per_day * span_days / max(n_rand_feeds, 1))
    rng = np.random.default_rng(args.seed)
    pool, pool_feeds = [], []
    for path, (item, t, f5, feed), rrow in zip(args.train, parts, rand_rows):
        keep = rng.random(int(feed.max()) + 1) < keep_frac
        m = keep[feed] & rrow; pool.append((item[m], t[m], f5[m]))
        pool_feeds.append(keep & (np.load(f"{args.randp}/{Path(path).name}_randp.npy") > args.randp_thr))
    pi = np.concatenate([p[0] for p in pool]); pt = np.concatenate([p[1] for p in pool]); pf = np.concatenate([p[2] for p in pool])
    block_s = int(args.block_days * 86400); pb = (pt - t_min) // block_s
    print(f"train pool (randomized feeds, keep {keep_frac:.3f} of {n_rand_feeds} over {span_days:.1f} d): {len(pi)} rows, "
          f"blocks of {args.block_days} d ({time.time() - t0:.0f} s)", flush=True)
    ev = ev_block = None
    for path, (item, t, f5, _), rrow in zip(args.train, parts, rand_rows):
        x = np.zeros((len(item), (14 if args.horizon else 9) + (1 if args.hist_later else 0)), np.float16); rb = (t - t_min) // block_s
        for b in np.unique(rb):
            m = rb == b; q = pb == b
            x[m, :9], _ = features(item[m], t[m], f5[m], pi[q], pt[q], pf[q], block_s)
            if args.horizon:
                x[m, 9:14] = horizon_cols(t[m], t_min + int(b) * block_s, min(t_min + (int(b) + 1) * block_s, t_max), features.last_n_earlier,
                                        features.last_next_gap, features.last_prev_gap)
        if args.hist_later:
            if ev is None:   # pool feeds' history events of all chunks (global feed ids), once
                parts_ev, base_id = [], 0
                for pth, pf_mask in zip(args.train, pool_feeds):
                    parts_ev.append(split_events(pth, pf_mask, base_id)); base_id += len(pf_mask)
                ev = [np.concatenate([e[k] for e in parts_ev]) for k in range(4)]
                ev_block = (ev[2] - t_min) // block_s
            feed_rows = np.repeat(np.arange(len(np.load(f"{path}/cand_off.npy")) - 1), np.diff(np.load(f"{path}/cand_off.npy")))
            uid = np.asarray(np.load(f"{path}/user_id.npy")).astype(np.int64)[feed_rows]
            col = x.shape[1] - 1
            for b in np.unique(rb):
                m = rb == b; q = ev_block == b
                x[m, col] = (np.log1p(hist_later(item[m], t[m], uid[m], ev[0][q], ev[1][q], ev[2][q], ev[3][q])) / 3.0).astype(np.float16)
            hl = x[:, col] > 0
            print(f"  {Path(path).name}: item in a later pool feed's history (other users): randomized rows {hl[rrow].mean():.4f}, production rows {hl[~rrow].mean():.4f}", flush=True)
        np.save(out / f"{Path(path).name}_x.npy", x)
        later = x[:, 0].astype(bool)
        print(f"{Path(path).name}: later {later.mean():.3f} (randomized rows {later[rrow].mean():.3f}, production rows {later[~rrow].mean():.3f}), "
              f"up {x[:, 1].astype(bool).mean():.4f} down {x[:, 2].astype(bool).mean():.4f} frozen {x[:, 3].astype(bool).mean():.4f} "
              f"short-up {x[:, 5].astype(bool).mean():.4f} prev {(x[:, 7] != 0).mean():.3f} ({time.time() - t0:.0f} s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--val", default="data/compact/val"); ap.add_argument("--test", default="data/compact/test")
    ap.add_argument("--train", nargs="*", default=[]); ap.add_argument("--train-pool-frac", type=float, default=0.032)
    ap.add_argument("--window-days", type=float, default=4.0); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--randp", default="", help="v2: dir of <chunk>_randp.npy -> pool = randomized train feeds only, in blocks")
    ap.add_argument("--randp-thr", type=float, default=0.5); ap.add_argument("--pool-per-day", type=float, default=28595 / 4.0)
    ap.add_argument("--block-days", type=float, default=4.0)
    ap.add_argument("--hist-later", action="store_true", help="v3: append 1 column, log1p(later feeds of other users in the row's "
                                                              "universe whose history holds the item) / 3")
    ap.add_argument("--horizon", action="store_true", help="v3: append 3 columns, log1p(hours to the end / from the start of the "
                                                         "row's universe: split for val / test, block for --randp train) / 5, "
                                                         "log1p(earlier appearances in it) / 3")
    args = ap.parse_args(); out = Path(args.out); out.mkdir(parents=True, exist_ok=True); window = int(args.window_days * 86400)
    t0 = time.time()
    for path in (args.val, args.test):  # pool = the split itself
        item, t, f5, row_feed = rows_of(path)
        x, st = features(item, t, f5, item, t, f5, window)
        if args.horizon:
            x = np.concatenate([x, horizon_cols(t, int(t.min()), int(t.max()), features.last_n_earlier, features.last_next_gap,
                                                features.last_prev_gap)], 1)
        if args.hist_later:
            uid = np.asarray(np.load(f"{path}/user_id.npy")).astype(np.int64)
            c = hist_later(item, t, uid[row_feed], *split_events(path))
            x = np.concatenate([x, (np.log1p(c) / 3.0).astype(np.float16)[:, None]], 1)
            print(f"  {Path(path).name}: item in a later feed's history (other users) {float((c > 0).mean()):.4f}", flush=True)
        np.save(out / f"{Path(path).name}_x.npy", x); print(f"{Path(path).name}: {st} ({time.time() - t0:.0f} s)", flush=True)
    if args.train and args.randp:
        train_randp(args, out, t0)
    elif args.train:
        parts = [rows_of(p) for p in args.train]
        rng = np.random.default_rng(args.seed)
        pool = []
        for (item, t, f5, feed) in parts:
            keep = rng.random(int(feed.max()) + 1) < args.train_pool_frac
            m = keep[feed]; pool.append((item[m], t[m], f5[m]))
        pi = np.concatenate([p[0] for p in pool]); pt = np.concatenate([p[1] for p in pool]); pf = np.concatenate([p[2] for p in pool])
        print(f"train pool: {len(pi)} rows ({time.time() - t0:.0f} s)", flush=True)
        for path, (item, t, f5, _) in zip(args.train, parts):
            x, st = features(item, t, f5, pi, pt, pf, window)
            np.save(out / f"{Path(path).name}_x.npy", x); print(f"{Path(path).name}: {st} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
