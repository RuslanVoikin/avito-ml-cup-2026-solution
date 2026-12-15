"""teacherT15n = teacher16 + T15n on ALL train rows (2026-11-16 ~19:00 MSK, box CPU; PREPARED, run only if BOTH hold:
(a) the s26 read-out supports the teacher-augmentation route (teacherT15 students carry beta >= 0.6 of T15s, r25 t >= 0) and (b) the
11-17 public probe #87 (T15n on #83) is positive). It is the distillation target for f5n students (xfeat_f5n inputs: the 15
xfeat_f5r columns + the 4 next-appearance columns), the T15n analogue of build_teacher_t15s.py (KD-pull theory: a student keeps only
1 / (1 + w) of what its teacher cannot see, so f5n students need a teacher that carries the next-appearance dose).

Exactly as build_teacher_t15s.py, with build_d15t_v8.py's T15n second stage:
  - next-appearance columns (up_next, dn_next, clip(10 * df5_next), up_next_long) for EVERY train row against the build_f5dyn v2
    randomized pool (seed 0, P > 0.5, 28,595 / 4 feeds per day, 4-day blocks; the same draw as build_d15t_v8.train_next and
    build_xfeat_next.py, so the fitting rows get identical values);
  - calibration a / TS / second stage fitted on the randomized feeds with the 20 % held-out feeds (seed 20261115), T15s's simple
    parameters; reproducibility check of the val term against the stored /workspace/d15t/T15n_val.npy (v8);
  - term for every train row in teacher units: out = teacher16 + sd_feed(teacher16) * T15n / a.
Writes /workspace/avito/runs/teacherT15n/<chunk>_scores.npy and report.json (~4 GB RAM peak per chunk on top of the fitting set).
    cd /workspace/avito && nice -n 19 env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=6 .venv/bin/python -I /workspace/d15t/build_teacher_t15n.py
"""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np

sys.path.insert(0, "/workspace/d15t")
import build_d15t as b  # noqa: E402
from build_d15t_v8 import nxt, rows_of  # noqa: E402

OUTT = Path("/workspace/avito/runs/teacherT15n")
NN = ["up_next", "dn_next", "d_next", "up_next_long"]


def next_all():
    """next-appearance columns for ALL rows of every train chunk (identical pool draw to build_d15t_v8.train_next)"""
    parts, rr = [], []
    for name in b.CHUNKS:
        item, t, f5, feed = rows_of(name); p = np.load(b.RP / f"{name}_randp.npy")
        parts.append((name, item, t, f5, feed, p)); rr.append((p > 0.5)[feed])
    t_min = min(int(x[2].min()) for x in parts); t_max = max(int(x[2].max()) for x in parts); span = (t_max - t_min) / 86400.0
    n_rand = sum(int((x[5] > 0.5).sum()) for x in parts); keep_frac = min(1.0, (28595 / 4.0) * span / max(n_rand, 1))
    rng = np.random.default_rng(0); pool = []
    for (name, item, t, f5, feed, p), r in zip(parts, rr):
        keep = rng.random(int(feed.max()) + 1) < keep_frac
        m = keep[feed] & r; pool.append((item[m], t[m], f5[m]))
    pi = np.concatenate([x[0] for x in pool]); pt = np.concatenate([x[1] for x in pool]); pf = np.concatenate([x[2] for x in pool])
    block = int(4 * 86400); pb = (pt - t_min) // block
    out = {}
    for (name, item, t, f5, feed, p), r in zip(parts, rr):
        x = np.zeros((len(item), 4), np.float32); rb = (t - t_min) // block
        for bb in np.unique(rb):
            m = rb == bb; q = pb == bb
            x[m] = nxt(item[m], t[m], f5[m], pi[q], pt[q], pf[q], min(t_min + (int(bb) + 1) * block, t_max))
        out[name] = x
    b.log(f"next-appearance columns for all train rows: keep_frac {keep_frac:.3f}, pool {len(pi)} rows; "
          f"up_next share {np.mean([v[:, 0].mean() for v in out.values()]):.4f}")
    return out


def main():
    OUTT.mkdir(parents=True, exist_ok=True); rep = {}
    nx_all = next_all()
    Xs, ys, ss, zs, ns = [], [], [], [], []
    for name in b.CHUNKS:
        keep = np.load(b.RP / f"{name}_randp.npy") > 0.5
        X, y, sizes, rows = b.load_split(name, keep)
        t_all = np.load(b.TCH / f"{name}_scores.npy", mmap_mode="r")
        Xs.append(X); ys.append(y); ss.append(sizes); zs.append(b.feed_z(np.asarray(t_all[rows], np.float64), sizes)); ns.append(nx_all[name][rows])
    X = np.concatenate(Xs); y = np.concatenate(ys); sizes = np.concatenate(ss); zt = np.concatenate(zs); nx = np.concatenate(ns); del Xs, ys, zs, ns
    feed = np.repeat(np.arange(len(sizes)), sizes)
    ho_feed = np.random.default_rng(20261115).random(len(sizes)) < 0.2; ho = ho_feed[feed]; tr = ~ho
    w = b.logistic(np.c_[zt[tr], np.log(X[tr, 6])].astype(np.float64), y[tr].astype(np.float64)); a = float(w[0])
    m0 = (w[0] * zt + w[1] * np.log(X[:, 6]) + w[2]).astype(np.float64)
    P = dict(objective="binary", metric="binary_logloss", learning_rate=0.05, num_leaves=63, min_data_in_leaf=1000, feature_fraction=0.9,
             bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, max_bin=255, num_threads=6, verbose=-1, seed=1, deterministic=True, force_row_wise=True)
    PS = dict(P, num_leaves=15, min_data_in_leaf=5000, learning_rate=0.03, lambda_l2=30.0)

    def fit(F, init, params, names):
        dtr = lgb.Dataset(F[tr], y[tr], init_score=init[tr], feature_name=names, free_raw_data=True)
        dho = lgb.Dataset(F[ho], y[ho], init_score=init[ho], reference=dtr)
        return lgb.train(params, dtr, 6000, valid_sets=[dho], valid_names=["ho"], callbacks=[lgb.early_stopping(150, verbose=False)])

    st = [b.NAMES.index(n) for n in b.STATIC]
    TS = fit(X[:, st], m0, P, b.STATIC)
    base1 = m0 + TS.predict(X[:, st], raw_score=True, num_iteration=TS.best_iteration)
    m = fit(np.c_[X, nx], base1, PS, b.NAMES + NN)
    rep.update({"a": a, "best_iter": m.best_iteration, "ho_logloss": float(m.best_score["ho"]["binary_logloss"])})
    b.log(f"T15n refit: best iter {m.best_iteration}, ho {rep['ho_logloss']:.6f}, a {a:.4f}")
    vi, vt, vf, _ = rows_of("val"); Xv = b.load_split("val", None, b.XF)[0]
    rv = m.predict(np.c_[Xv, nxt(vi, vt, vf, vi, vt, vf, int(vt.max()))], raw_score=True, num_iteration=m.best_iteration)
    ref = b.OUT / "T15n_val.npy"
    rep["val_check_max_abs_diff"] = float(np.abs(rv - np.load(ref)).max()) if ref.exists() else None
    b.log(f"val term vs stored T15n_val.npy: max |diff| {rep['val_check_max_abs_diff']}")
    del X, y, zt, m0, base1, nx
    for name in b.CHUNKS:
        Xc, _, sizes_c, _ = b.load_split(name, None)
        r = m.predict(np.c_[Xc, nx_all[name]], raw_score=True, num_iteration=m.best_iteration) / a      # within-feed z units
        t = np.load(b.TCH / f"{name}_scores.npy").astype(np.float64)
        off = np.r_[0, np.cumsum(sizes_c)]; fd = np.repeat(np.arange(len(sizes_c)), sizes_c)
        mean = np.add.reduceat(t, off[:-1]) / sizes_c; sd = np.sqrt(np.maximum(np.add.reduceat(t * t, off[:-1]) / sizes_c - mean ** 2, 1e-12))
        np.save(OUTT / f"{name}_scores.npy", (t + sd[fd] * r).astype(np.float32))
        rep[name] = {"rows": int(len(t)), "teacher_sd_mean": float(sd.mean()), "term_sd_z": float(r.std()), "term_mean_z": float(r.mean())}
        b.log(f"{name}: rows {len(t)}, teacher within-feed sd {sd.mean():.3f}, term sd {r.std():.3f} z")
        del Xc, nx_all[name]
    (OUTT / "report.json").write_text(json.dumps(rep, indent=2)); b.log("done")


if __name__ == "__main__":
    main()
