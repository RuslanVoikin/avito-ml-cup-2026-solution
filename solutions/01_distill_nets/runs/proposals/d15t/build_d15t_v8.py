"""T15n and T15k (2026-11-15 ~14:35 UTC, box CPU), judged against T15s by the rule fixed before reading (replace only at
>= +0.0003 on BOTH plain and dense val).
  T15n = T15s + 4 NEXT-appearance columns (the f5 move at the very next appearance is the informative one —
         CTR x1.56 val / x1.61 train — while the 15 columns hold the move at the LAST later appearance and a 15 min-3 h short-up):
         up_next, dn_next, clip(10 * (f5_next - f5_now)), up_next_long (> 3 h later). Pools exactly as xfeat_f5r: train = the
         build_f5dyn v2 randomized pool (seed 0, P > 0.5, 28595/4 feeds per day, 4-day blocks); val / test = their own split;
         dense val = val + test (as f5_dense_val.py).
  T15k = T15s + the candidate's category as a categorical feature (dynamics semantics may differ by category).
Writes OUT/{T15n,T15k}_{val,valdense,test}.npy, OUT/report_v8.json."""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np

sys.path.insert(0, "/workspace/d15t")
import build_d15t as b  # noqa: E402

OUT = b.OUT; SHIFT = 33; DC = b.DC


def nxt(q_item, q_t, q_f5, p_item, p_t, p_f5, end):
    o = np.lexsort((p_t, p_item)); pk = (p_item[o] << SHIFT) | p_t[o]; pt = p_t[o]; pf = p_f5[o]
    base = q_item << SHIFT
    lo = np.searchsorted(pk, base | q_t, side="right"); hi = np.searchsorted(pk, base | np.minimum(end, (1 << SHIFT) - 1), side="right")
    has = hi > lo; k = np.minimum(lo, len(pk) - 1)
    d = np.where(has, pf[k] - q_f5, 0.0); gap = np.where(has, pt[k] - q_t, 0)
    x = np.zeros((len(q_item), 4), np.float32)
    x[:, 0] = has & (d > 0); x[:, 1] = has & (d < 0); x[:, 2] = np.clip(10 * d, -1, 1); x[:, 3] = has & (d > 0) & (gap > 3 * 3600)
    return x


def rows_of(name):
    d = DC / name; off = np.load(d / "cand_off.npy").astype(np.int64); sz = np.diff(off)
    item = np.load(d / "cand_item.npy").astype(np.int64); f5 = np.load(d / "cand_f.npy", mmap_mode="r")[:, 4].astype(np.float32)
    t = np.repeat(np.load(d / "timestamp.npy").astype(np.int64), sz); feed = np.repeat(np.arange(len(sz)), sz)
    return item, t, f5, feed


def train_next():
    parts, rr = [], []
    for name in b.CHUNKS:
        item, t, f5, feed = rows_of(name); p = np.load(b.RP / f"{name}_randp.npy")
        parts.append((item, t, f5, feed, p)); rr.append((p > 0.5)[feed])
    t_min = min(int(x[1].min()) for x in parts); t_max = max(int(x[1].max()) for x in parts); span = (t_max - t_min) / 86400.0
    n_rand = sum(int((x[4] > 0.5).sum()) for x in parts); keep_frac = min(1.0, (28595 / 4.0) * span / max(n_rand, 1))
    rng = np.random.default_rng(0); pool = []
    for (item, t, f5, feed, p), r in zip(parts, rr):
        keep = rng.random(int(feed.max()) + 1) < keep_frac
        m = keep[feed] & r; pool.append((item[m], t[m], f5[m]))
    pi = np.concatenate([x[0] for x in pool]); pt = np.concatenate([x[1] for x in pool]); pf = np.concatenate([x[2] for x in pool])
    block = int(4 * 86400); pb = (pt - t_min) // block
    out = []
    for (item, t, f5, feed, p), r in zip(parts, rr):
        qi, qt, qf = item[r], t[r], f5[r]; x = np.zeros((len(qi), 4), np.float32); rb = (qt - t_min) // block
        for bb in np.unique(rb):
            m = rb == bb; q = pb == bb
            x[m] = nxt(qi[m], qt[m], qf[m], pi[q], pt[q], pf[q], min(t_min + (int(bb) + 1) * block, t_max))
        out.append(x)
    b.log(f"train next-appearance columns: keep_frac {keep_frac:.3f}, pool {len(pi)} rows; up_next share {np.concatenate(out)[:, 0].mean():.4f}")
    return np.concatenate(out)


def main():
    rep = {}
    nx_tr = train_next()
    vi, vt, vf, _ = rows_of("val"); ti, tt, tf, _ = rows_of("test")
    nx = {"val": nxt(vi, vt, vf, vi, vt, vf, int(vt.max())),
          "valdense": nxt(vi, vt, vf, np.r_[vi, ti], np.r_[vt, tt], np.r_[vf, tf], int(tt.max())),
          "test": nxt(ti, tt, tf, ti, tt, tf, int(tt.max()))}
    rep["up_next_share"] = {k: float(v[:, 0].mean()) for k, v in nx.items()}; rep["up_next_share"]["train"] = float(nx_tr[:, 0].mean())
    b.log(f"up_next share: {rep['up_next_share']}")
    Xs, ys, ss, zs, cs = [], [], [], [], []
    for name in b.CHUNKS:
        keep = np.load(b.RP / f"{name}_randp.npy") > 0.5
        X, y, sizes, rows = b.load_split(name, keep)
        t_all = np.load(b.TCH / f"{name}_scores.npy", mmap_mode="r")
        Xs.append(X); ys.append(y); ss.append(sizes); zs.append(b.feed_z(np.asarray(t_all[rows], np.float64), sizes))
        cs.append(np.load(DC / name / "cand_cat.npy", mmap_mode="r")[rows].astype(np.int32))
    X = np.concatenate(Xs); y = np.concatenate(ys); sizes = np.concatenate(ss); zt = np.concatenate(zs); cat = np.concatenate(cs); del Xs, ys, zs, cs
    assert len(nx_tr) == len(X), (len(nx_tr), len(X))
    feed = np.repeat(np.arange(len(sizes)), sizes)
    ho_feed = np.random.default_rng(20261115).random(len(sizes)) < 0.2; ho = ho_feed[feed]; tr = ~ho
    w = b.logistic(np.c_[zt[tr], np.log(X[tr, 6])].astype(np.float64), y[tr].astype(np.float64))
    m0 = (w[0] * zt + w[1] * np.log(X[:, 6]) + w[2]).astype(np.float64)
    P = dict(objective="binary", metric="binary_logloss", learning_rate=0.05, num_leaves=63, min_data_in_leaf=1000, feature_fraction=0.9,
             bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, max_bin=255, num_threads=8, verbose=-1, seed=1, deterministic=True, force_row_wise=True)
    PS = dict(P, num_leaves=15, min_data_in_leaf=5000, learning_rate=0.03, lambda_l2=30.0)

    def fit(F, init, params, names, cat_feat="auto"):
        dtr = lgb.Dataset(F[tr], y[tr], init_score=init[tr], feature_name=names, categorical_feature=cat_feat, free_raw_data=True)
        dho = lgb.Dataset(F[ho], y[ho], init_score=init[ho], reference=dtr)
        return lgb.train(params, dtr, 6000, valid_sets=[dho], valid_names=["ho"], callbacks=[lgb.early_stopping(150, verbose=False)])

    st = [b.NAMES.index(n) for n in b.STATIC]
    TS = fit(X[:, st], m0, P, b.STATIC)
    base1 = m0 + TS.predict(X[:, st], raw_score=True, num_iteration=TS.best_iteration)
    NN = ["up_next", "dn_next", "d_next", "up_next_long"]
    val_X = {nm: b.load_split("test" if nm == "test" else "val", None, xf)[0] for nm, xf in (("val", b.XF), ("valdense", b.XFD), ("test", b.XF))}
    vcat = np.load(DC / "val" / "cand_cat.npy").astype(np.int32); tcat = np.load(DC / "test" / "cand_cat.npy").astype(np.int32)
    for tag, F, names, extra, cf in (("T15n", np.c_[X, nx_tr], b.NAMES + NN, lambda nm: nx[nm], "auto"),
                                     ("T15k", np.c_[X, cat.astype(np.float32)], b.NAMES + ["cat"], lambda nm: (tcat if nm == "test" else vcat).astype(np.float32)[:, None], ["cat"])):
        m = fit(F, base1, PS, names, cf)
        b.log(f"{tag}: best iter {m.best_iteration}, ho {m.best_score['ho']['binary_logloss']:.6f}")
        rep[tag] = {"best_iter": m.best_iteration, "ho_logloss": float(m.best_score["ho"]["binary_logloss"])}
        for nm, Xv in val_X.items():
            np.save(OUT / f"{tag}_{nm}.npy", m.predict(np.c_[Xv, extra(nm)], raw_score=True, num_iteration=m.best_iteration).astype(np.float32))
    (OUT / "report_v8.json").write_text(json.dumps(rep, indent=2)); b.log("done")


if __name__ == "__main__":
    main()
