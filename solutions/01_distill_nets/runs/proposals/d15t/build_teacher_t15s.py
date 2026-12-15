"""teacherT15 = teacher16 + T15s on ALL train rows (2026-11-15 ~12:50 UTC, box CPU) — the f5-aware distillation target
for students WITH f5 inputs (successor of runs/teacher18 = teacher16 + the hand rule). T15s is refit exactly as in build_d15t_v3.py
(randomized feeds, held-out 20 %, calibration a, TS stage, simple second stage), then its DYNAMICS residual (T15s, not TS) is
predicted for every train row from the test-faithful xfeat_f5r inputs and added in teacher units: term = sd_feed(teacher) * T15s / a
(T15s / a is in within-feed z units). Writes /workspace/avito/runs/teacherT15/<chunk>_scores.npy and a report.
    cd /workspace/avito && nice -n 19 env OMP_NUM_THREADS=6 .venv/bin/python -I /workspace/d15t/build_teacher_t15s.py
"""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np

sys.path.insert(0, "/workspace/d15t")
import build_d15t as b  # noqa: E402

OUTT = Path("/workspace/avito/runs/teacherT15")


def main():
    OUTT.mkdir(parents=True, exist_ok=True); rep = {}
    Xs, ys, ss, zs = [], [], [], []
    for name in b.CHUNKS:
        keep = np.load(b.RP / f"{name}_randp.npy") > 0.5
        X, y, sizes, rows = b.load_split(name, keep)
        t_all = np.load(b.TCH / f"{name}_scores.npy", mmap_mode="r")
        Xs.append(X); ys.append(y); ss.append(sizes); zs.append(b.feed_z(np.asarray(t_all[rows], np.float64), sizes))
    X = np.concatenate(Xs); y = np.concatenate(ys); sizes = np.concatenate(ss); zt = np.concatenate(zs); del Xs, ys, zs
    feed = np.repeat(np.arange(len(sizes)), sizes)
    ho_feed = np.random.default_rng(20261115).random(len(sizes)) < 0.2; ho = ho_feed[feed]; tr = ~ho
    w = b.logistic(np.c_[zt[tr], np.log(X[tr, 6])].astype(np.float64), y[tr].astype(np.float64)); a = float(w[0])
    m0 = (w[0] * zt + w[1] * np.log(X[:, 6]) + w[2]).astype(np.float64)
    P = dict(objective="binary", metric="binary_logloss", learning_rate=0.05, num_leaves=63, min_data_in_leaf=1000, feature_fraction=0.9,
             bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, max_bin=255, num_threads=6, verbose=-1, seed=1, deterministic=True, force_row_wise=True)

    def fit(F, init, params, names):
        dtr = lgb.Dataset(F[tr], y[tr], init_score=init[tr], feature_name=names, free_raw_data=True)
        dho = lgb.Dataset(F[ho], y[ho], init_score=init[ho], reference=dtr)
        return lgb.train(params, dtr, 6000, valid_sets=[dho], valid_names=["ho"], callbacks=[lgb.early_stopping(150, verbose=False)])

    st = [b.NAMES.index(n) for n in b.STATIC]
    TS = fit(X[:, st], m0, P, b.STATIC)
    base1 = m0 + TS.predict(X[:, st], raw_score=True, num_iteration=TS.best_iteration)
    m = fit(X, base1, dict(P, num_leaves=15, min_data_in_leaf=5000, learning_rate=0.03, lambda_l2=30.0), b.NAMES)
    b.log(f"T15s refit: best iter {m.best_iteration}, ho {m.best_score['ho']['binary_logloss']:.6f}, a {a:.4f}")
    # reproducibility check against the stored v3 val term
    Xv = b.load_split("val", None, b.XF)[0]; rv = m.predict(Xv, raw_score=True, num_iteration=m.best_iteration)
    ref = np.load(b.OUT / "T15s_val.npy"); rep["val_check_max_abs_diff"] = float(np.abs(rv - ref).max())
    b.log(f"val term vs stored T15s_val.npy: max |diff| {rep['val_check_max_abs_diff']:.2e}")
    del X, y, zt, m0, base1
    for name in b.CHUNKS:
        Xc, _, sizes_c, _ = b.load_split(name, None)
        r = m.predict(Xc, raw_score=True, num_iteration=m.best_iteration) / a          # within-feed z units
        t = np.load(b.TCH / f"{name}_scores.npy").astype(np.float64)
        off = np.r_[0, np.cumsum(sizes_c)]; fd = np.repeat(np.arange(len(sizes_c)), sizes_c)
        mean = np.add.reduceat(t, off[:-1]) / sizes_c; sd = np.sqrt(np.maximum(np.add.reduceat(t * t, off[:-1]) / sizes_c - mean ** 2, 1e-12))
        out = (t + sd[fd] * r).astype(np.float32)
        np.save(OUTT / f"{name}_scores.npy", out)
        rep[name] = {"rows": int(len(t)), "teacher_sd_mean": float(sd.mean()), "term_sd_z": float(r.std()), "term_mean_z": float(r.mean())}
        b.log(f"{name}: rows {len(t)}, teacher within-feed sd {sd.mean():.3f}, term sd {r.std():.3f} z")
        del Xc
    (OUTT / "report.json").write_text(json.dumps(rep, indent=2)); b.log("done")


if __name__ == "__main__":
    main()
