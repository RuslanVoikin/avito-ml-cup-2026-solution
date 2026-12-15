"""D15T v3 (2026-11-15 ~12:20 UTC, box CPU): regularized variants of T15, judged by the rule fixed before reading
(replace T15 only at >= +0.0002 vs T15's PRIMARY on BOTH plain and dense val):
  T15s  simpler second stage (literature: keep the meta-learner simple): num_leaves 15, min_data_in_leaf 5000, lr 0.03, l2 30
  T15m  monotone signs on the f5 direction columns: up +1, short_up +1, dlast10 +1, down -1, frozen -1 (others free)
Same pool, held-out feeds, calibration and TS stage as build_d15t.py. Writes OUT/{T15s,T15m}_{val,valdense,test}.npy, OUT/report_v3.json.
"""
import json
import sys

import lightgbm as lgb
import numpy as np

sys.path.insert(0, "/workspace/d15t")
import build_d15t as b  # noqa: E402

OUT = b.OUT


def main():
    rep = {}
    Xs, ys, ss, zs = [], [], [], []
    for name in b.CHUNKS:
        keep = np.load(b.RP / f"{name}_randp.npy") > 0.5
        X, y, sizes, rows = b.load_split(name, keep)
        t_all = np.load(b.TCH / f"{name}_scores.npy", mmap_mode="r")
        Xs.append(X); ys.append(y); ss.append(sizes); zs.append(b.feed_z(np.asarray(t_all[rows], np.float64), sizes))
    X = np.concatenate(Xs); y = np.concatenate(ys); sizes = np.concatenate(ss); zt = np.concatenate(zs); del Xs, ys, zs
    feed = np.repeat(np.arange(len(sizes)), sizes)
    ho_feed = np.random.default_rng(20261115).random(len(sizes)) < 0.2; ho = ho_feed[feed]; tr = ~ho
    w = b.logistic(np.c_[zt[tr], np.log(X[tr, 6])].astype(np.float64), y[tr].astype(np.float64))
    m0 = (w[0] * zt + w[1] * np.log(X[:, 6]) + w[2]).astype(np.float64)
    P = dict(objective="binary", metric="binary_logloss", learning_rate=0.05, num_leaves=63, min_data_in_leaf=1000, feature_fraction=0.9,
             bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, max_bin=255, num_threads=6, verbose=-1, seed=1, deterministic=True,
             force_row_wise=True)

    def fit(F, init, params, names):
        dtr = lgb.Dataset(F[tr], y[tr], init_score=init[tr], feature_name=names, free_raw_data=True)
        dho = lgb.Dataset(F[ho], y[ho], init_score=init[ho], reference=dtr)
        return lgb.train(params, dtr, 6000, valid_sets=[dho], valid_names=["ho"], callbacks=[lgb.early_stopping(150, verbose=False)])

    st = [b.NAMES.index(n) for n in b.STATIC]
    TS = fit(X[:, st], m0, P, b.STATIC)
    base1 = m0 + TS.predict(X[:, st], raw_score=True, num_iteration=TS.best_iteration)
    splits = {nm: b.load_split("test" if nm == "test" else "val", None, xf)[0] for nm, xf in (("val", b.XF), ("valdense", b.XFD), ("test", b.XF))}
    mono = [0] * len(b.NAMES)
    for nm, sgn in (("up", 1), ("short_up", 1), ("dlast10", 1), ("down", -1), ("frozen", -1)):
        mono[b.NAMES.index(nm)] = sgn
    variants = {"T15s": dict(P, num_leaves=15, min_data_in_leaf=5000, learning_rate=0.03, lambda_l2=30.0),
                "T15m": dict(P, monotone_constraints=mono, monotone_constraints_method="advanced")}
    for tag, params in variants.items():
        m = fit(X, base1, params, b.NAMES)
        b.log(f"{tag}: best iter {m.best_iteration}, ho {m.best_score['ho']['binary_logloss']:.6f}")
        rep[tag] = {"best_iter": m.best_iteration, "ho_logloss": float(m.best_score["ho"]["binary_logloss"])}
        for nm, Xv in splits.items():
            np.save(OUT / f"{tag}_{nm}.npy", m.predict(Xv, raw_score=True, num_iteration=m.best_iteration).astype(np.float32))
    (OUT / "report_v3.json").write_text(json.dumps(rep, indent=2)); b.log("done")


if __name__ == "__main__":
    main()
