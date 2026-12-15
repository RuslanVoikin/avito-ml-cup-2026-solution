"""teacherT15n_cf = teacherT15n with the T15n term on the RANDOMIZED train rows replaced by a K-fold OUT-OF-FOLD prediction
(2026-11-19 ~15:10 MSK; KD-target-leak hypothesis after #115: full-data F5R twins 272 / 274 against the
hold-out 311 / 313 inside blend 124).

Why: build_teacher_t15n.py fits the T15n second stage on 80 % of the randomized train feeds (P(randomized) > 0.5) and then writes
teacher16 + sd · term / a for EVERY train row, so on the randomized rows the KD target carries memorised labels (stored T15s gains
+0.0037 NDCG in-sample there vs +0.0012-0.0016 honest). Production rows were never in the fit pool and keep the stored values EXACTLY.

Per fold k (K folds over the randomized feeds, numpy default_rng(20261119)): the two stages of build_teacher_t15n.py (m0 logistic
calibration of z(teacher16) and log M; TS on the 7 static columns; the PS second stage on the 22 + 4 next-appearance columns, the same
parameters) fitted on the randomized feeds of the OTHER K-1 folds with an inner 20 % early-stopping split (default_rng(20261115 + k)),
then the second-stage margin / a_k predicted for the fold's own rows. As in build_teacher_t15n.py the term is the second-stage margin
WITHOUT its init score. The next-appearance columns are read from xfeat_f5n columns 15-18 (identical pool draw, see build_t15_ho.py).

Report (report.json): per fold best iterations / a_k; on the randomized feeds the NDCG of z(teacher16), z(teacher16) + stored term
(in-sample), z(teacher16) + out-of-fold term (expected to fall to the honest level); per chunk the mean |change| of the term.
    cd /workspace/avito && nice -n 19 env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=16 .venv/bin/python -I /workspace/d15t/build_teacher_t15n_cf.py --k 5 --threads 16
Writes /workspace/avito/runs/teacherT15n_cf/<chunk>_scores.npy (float32, row-aligned like teacherT15n) + report.json.
"""
import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np

sys.path.insert(0, "/workspace/d15t")
import build_d15t as b  # noqa: E402

SRC = Path("/workspace/avito/runs/teacherT15n"); OUTT = Path("/workspace/avito/runs/teacherT15n_cf")
XFN = Path("/workspace/avito/xfeat_f5n")
NN = ["up_next", "dn_next", "d_next", "up_next_long"]


def ndcg_feeds(y, s, sizes):
    off = np.r_[0, np.cumsum(sizes)]
    return float(b.ndcg_per_feed(off, y.astype(np.float64), s.astype(np.float64)).mean())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--k", type=int, default=5); ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()
    OUTT.mkdir(parents=True, exist_ok=True); rep = {"k": args.k, "folds": {}}
    Xs, ys, ss, zs, ns, rowsl, rsl = [], [], [], [], [], [], []
    for name in b.CHUNKS:
        keep = np.load(b.RP / f"{name}_randp.npy") > 0.5
        X, y, sizes, rows = b.load_split(name, keep)
        t_all = np.load(b.TCH / f"{name}_scores.npy", mmap_mode="r"); tn_all = np.load(SRC / f"{name}_scores.npy", mmap_mode="r")
        t = np.asarray(t_all[rows], np.float64); tn = np.asarray(tn_all[rows], np.float64)
        off = np.r_[0, np.cumsum(sizes)]; fd = np.repeat(np.arange(len(sizes)), sizes)
        mean = np.add.reduceat(t, off[:-1]) / sizes; sd = np.sqrt(np.maximum(np.add.reduceat(t * t, off[:-1]) / sizes - mean ** 2, 1e-12))
        xn = np.load(XFN / f"{name}_x.npy", mmap_mode="r"); assert xn.shape[1] == 19, xn.shape
        Xs.append(X); ys.append(y); ss.append(sizes); zs.append(b.feed_z(t, sizes)); ns.append(np.asarray(xn[rows][:, 15:19], np.float32))
        rowsl.append(rows); rsl.append((tn - t) / sd[fd])                  # stored (in-sample) term in z units
        b.log(f"{name}: randomized feeds {len(sizes)}, rows {len(y)}")
    X = np.concatenate(Xs); y = np.concatenate(ys); sizes = np.concatenate(ss); zt = np.concatenate(zs); nx = np.concatenate(ns)
    r_old = np.concatenate(rsl); del Xs, zs, ns, rsl
    nf = len(sizes); feed = np.repeat(np.arange(nf), sizes)
    fold_feed = np.random.default_rng(20261119).integers(0, args.k, nf); fold = fold_feed[feed]
    P = dict(objective="binary", metric="binary_logloss", learning_rate=0.05, num_leaves=63, min_data_in_leaf=1000, feature_fraction=0.9,
             bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, max_bin=255, num_threads=args.threads, verbose=-1, seed=1,
             deterministic=True, force_row_wise=True)
    PS = dict(P, num_leaves=15, min_data_in_leaf=5000, learning_rate=0.03, lambda_l2=30.0)
    st = [b.NAMES.index(n) for n in b.STATIC]
    r_oof = np.full(len(y), np.nan)
    for kk in range(args.k):
        in_feed = fold_feed != kk; es_feed = np.random.default_rng(20261115 + kk).random(nf) < 0.2
        tr = (in_feed & ~es_feed)[feed]; ho = (in_feed & es_feed)[feed]; out = fold == kk
        w = b.logistic(np.c_[zt[tr], np.log(X[tr, 6])].astype(np.float64), y[tr].astype(np.float64)); a = float(w[0])
        m0 = (w[0] * zt + w[1] * np.log(X[:, 6]) + w[2]).astype(np.float64)

        def fit(F, init, params, names):
            dtr = lgb.Dataset(F[tr], y[tr], init_score=init[tr], feature_name=names, free_raw_data=True)
            dho = lgb.Dataset(F[ho], y[ho], init_score=init[ho], reference=dtr)
            return lgb.train(params, dtr, 6000, valid_sets=[dho], valid_names=["ho"], callbacks=[lgb.early_stopping(150, verbose=False)])

        TS = fit(X[:, st], m0, P, b.STATIC)
        base1 = m0 + TS.predict(X[:, st], raw_score=True, num_iteration=TS.best_iteration)
        F2 = np.c_[X, nx]
        m = fit(F2, base1, PS, b.NAMES + NN)
        r_oof[out] = m.predict(F2[out], raw_score=True, num_iteration=m.best_iteration) / a
        rep["folds"][kk] = {"a": a, "ts_best": TS.best_iteration, "best_iter": m.best_iteration,
                            "ho_logloss": float(m.best_score["ho"]["binary_logloss"]), "out_rows": int(out.sum())}
        b.log(f"fold {kk}: a {a:.4f}, TS {TS.best_iteration}, T15n {m.best_iteration} iters, ho {rep['folds'][kk]['ho_logloss']:.6f}, "
              f"out rows {int(out.sum())}")
        del m0, base1, F2, TS, m
    assert np.isfinite(r_oof).all()
    rep["ndcg_randomized"] = {"z(teacher16)": ndcg_feeds(y, zt, sizes), "+ stored term (in-sample)": ndcg_feeds(y, zt + r_old, sizes),
                              "+ out-of-fold term": ndcg_feeds(y, zt + r_oof, sizes)}
    rep["term_corr_old_oof"] = float(np.corrcoef(r_old, r_oof)[0, 1]); rep["term_sd"] = {"old": float(r_old.std()), "oof": float(r_oof.std())}
    b.log(f"randomized feeds NDCG: {rep['ndcg_randomized']}; corr(stored, oof) {rep['term_corr_old_oof']:.4f}")
    o = 0
    for name, rows in zip(b.CHUNKS, rowsl):
        t = np.load(b.TCH / f"{name}_scores.npy").astype(np.float64); tn = np.load(SRC / f"{name}_scores.npy").astype(np.float32)
        d = b.DC / name; sizes_c = np.diff(np.load(d / "cand_off.npy")); off = np.r_[0, np.cumsum(sizes_c)]
        fd = np.repeat(np.arange(len(sizes_c)), sizes_c)
        mean = np.add.reduceat(t, off[:-1]) / sizes_c; sd = np.sqrt(np.maximum(np.add.reduceat(t * t, off[:-1]) / sizes_c - mean ** 2, 1e-12))
        n = int(rows.sum()); new = tn.copy()
        new[rows] = (t[rows] + sd[fd][rows] * r_oof[o:o + n]).astype(np.float32)
        rep[name] = {"rows": int(len(t)), "randomized_rows": n, "mean_abs_term_change": float(np.abs(r_oof[o:o + n] - r_old[o:o + n]).mean()),
                     "production_rows_unchanged": bool((new[~rows] == tn[~rows]).all())}
        np.save(OUTT / f"{name}_scores.npy", new)
        b.log(f"{name}: wrote {len(new)} rows ({n} randomized, mean |Δterm| {rep[name]['mean_abs_term_change']:.4f} z)")
        o += n
    (OUTT / "report.json").write_text(json.dumps(rep, indent=2)); b.log("done")


if __name__ == "__main__":
    main()
