"""D15T: the f5-dynamics GBDT term fitted ON TOP OF THE TEACHER instead of a static model (2026-11-15, box, CPU only).

D15 = binary LightGBM residual over S (a static GBDT on f1-f5, cold, M) on randomized train feeds; over B on val
it is ~0 (warm rows lose: the network already knows what the f5 movement of a popular item implies -> double counting).
D15T asks the same question relative to what the network knows: on the same randomized train feeds (P > 0.5, the test-faithful
xfeat_f5r pool) and the same 20 % held-out feeds (seed 20261115):
  m0  = a * z_teacher + b * log M + c       (logistic calibration of teacher16's within-feed z on the training part)
  TS  = binary residual over m0 on the 7 static features            (static corrections of the teacher)
  T15 = binary residual over m0 + TS on static + 15 dynamics        -> the term   (PRIMARY)
  T15nc = the same without the cold flag
No val labels anywhere. Writes OUT/<model>_<split>.npy (raw residual margins; split = val, valdense, test, ho), OUT/report.json
with the calibration (a, b, c) — the term enters a z-scored blend as  + term / a.
    cd /workspace/avito && nice -n 19 env OMP_NUM_THREADS=6 .venv/bin/python -I /workspace/d15t/build_d15t.py
"""
import json
import sys
import time
import zipfile
from pathlib import Path

import lightgbm as lgb
import numpy as np

sys.path.insert(0, "/workspace/avito/src")
from avito.metric import ndcg_per_feed  # noqa: E402

ROOT = Path("/workspace/avito"); OUT = Path("/workspace/d15t")
XF, XFD, MT, RP, DC, TCH = (ROOT / "xfeat_f5r", ROOT / "xfeat_f5r_denseval", ROOT / "runs/multi_clean_tables", ROOT / "runs/randp",
                            ROOT / "data/compact", ROOT / "runs/teacher16")
CHUNKS = [f"train_{a:03d}_{a + 63:03d}" for a in range(0, 512, 64)]
STATIC = ["f1", "f2", "f3", "f4", "f5", "cold", "M"]
DYN = ["later", "up", "down", "frozen", "lgap_last", "short_up", "lcount_later", "sign_prev", "dlast10",
       "h_end", "h_start", "learlier", "h_next", "h_prev", "hist_later"]
NAMES = STATIC + DYN
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.0f} s] {msg}", flush=True)


def cold_of(name):
    npz = MT / f"{name}_i2v.npz"
    with zipfile.ZipFile(npz) as zf, zf.open("table.npy") as f:
        ver = np.lib.format.read_magic(f)
        shape = (np.lib.format.read_array_header_1_0(f) if ver == (1, 0) else np.lib.format.read_array_header_2_0(f))[0]
    with np.load(npz) as z:
        return np.asarray(z["cand_idx"]) >= int(shape[0]) - 1


def feed_z(s, sizes):
    off = np.r_[0, np.cumsum(sizes)]; feed = np.repeat(np.arange(len(sizes)), sizes)
    mean = np.add.reduceat(s, off[:-1]) / sizes; var = np.add.reduceat(s * s, off[:-1]) / sizes - mean ** 2
    return ((s - mean[feed]) / np.sqrt(np.maximum(var, 1e-12))[feed]).astype(np.float32)


def load_split(name, feed_keep=None, xf_dir=XF):
    d = DC / name; off = np.load(d / "cand_off.npy"); sizes = np.diff(off)
    keep = np.ones(len(sizes), bool) if feed_keep is None else feed_keep
    rows = np.repeat(keep, sizes)
    xf = np.load(xf_dir / f"{name}_x.npy", mmap_mode="r"); assert xf.shape == (off[-1], 15), (name, xf.shape)
    cf = np.load(d / "cand_f.npy", mmap_mode="r"); cold = cold_of(name)
    X = np.empty((int(rows.sum()), len(NAMES)), np.float32)
    X[:, 0:5] = cf[rows]; X[:, 5] = cold[rows]; X[:, 6] = np.repeat(sizes, sizes)[rows]; X[:, 7:] = xf[rows]
    y = np.load(d / "cand_target.npy", mmap_mode="r")[rows].astype(np.float32) if (d / "cand_target.npy").exists() else None
    return X, y, sizes[keep], rows


def logistic(F, y, iters=25):
    """Newton logistic regression with intercept; F: (n, k) float64"""
    A = np.c_[F, np.ones(len(F))]; w = np.zeros(A.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(A @ w))); g = A.T @ (y - p); H = (A * (p * (1 - p))[:, None]).T @ A
        step = np.linalg.solve(H + 1e-6 * np.eye(len(w)), g); w += step
        if np.abs(step).max() < 1e-8:
            break
    return w


def main():
    OUT.mkdir(parents=True, exist_ok=True); report = {}
    Xs, ys, ss, zs = [], [], [], []
    for name in CHUNKS:
        keep = np.load(RP / f"{name}_randp.npy") > 0.5
        X, y, sizes, rows = load_split(name, keep)
        t_all = np.load(TCH / f"{name}_scores.npy", mmap_mode="r"); assert len(t_all) == len(rows), (name, len(t_all), len(rows))
        z = feed_z(np.asarray(t_all[rows], np.float64), sizes)
        Xs.append(X); ys.append(y); ss.append(sizes); zs.append(z)
        log(f"{name}: {int(keep.sum())} randomized feeds, {len(y)} rows")
    X = np.concatenate(Xs); y = np.concatenate(ys); sizes = np.concatenate(ss); zt = np.concatenate(zs); del Xs, ys, zs
    n_feeds = len(sizes); feed = np.repeat(np.arange(n_feeds), sizes)
    ho_feed = np.random.default_rng(20261115).random(n_feeds) < 0.2; ho = ho_feed[feed]; tr = ~ho
    log(f"pool {n_feeds} feeds, {len(y)} rows, CTR {y.mean():.5f}, held-out feeds {int(ho_feed.sum())}")
    w = logistic(np.c_[zt[tr], np.log(X[tr, 6])].astype(np.float64), y[tr].astype(np.float64))
    a, b, c = (float(v) for v in w); report["calibration"] = {"a": a, "b_logM": b, "c": c}
    m0 = (a * zt + b * np.log(X[:, 6]) + c).astype(np.float64)
    log(f"teacher calibration: a {a:.4f} (per z unit), b {b:.4f} (log M), c {c:.4f}")
    params = dict(objective="binary", metric="binary_logloss", learning_rate=0.05, num_leaves=63, min_data_in_leaf=1000,
                  feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, max_bin=255, num_threads=6, verbose=-1,
                  seed=1, deterministic=True, force_row_wise=True)
    cb = [lgb.early_stopping(100, verbose=False), lgb.log_evaluation(200)]

    def fit(cols, init, tag):
        dtr = lgb.Dataset(X[tr][:, cols], y[tr], init_score=init[tr], feature_name=[NAMES[i] for i in cols], free_raw_data=True)
        dho = lgb.Dataset(X[ho][:, cols], y[ho], init_score=init[ho], reference=dtr)
        m = lgb.train(params, dtr, 4000, valid_sets=[dho], valid_names=["ho"], callbacks=cb)
        imp = dict(zip(m.feature_name(), [round(float(v), 1) for v in m.feature_importance("gain")]))
        report.setdefault("models", {})[tag] = {"best_iter": m.best_iteration, "ho_logloss": float(m.best_score["ho"]["binary_logloss"]), "gain": imp}
        log(f"{tag}: best iter {m.best_iteration}, ho logloss {m.best_score['ho']['binary_logloss']:.6f}")
        return m

    st = [NAMES.index(n) for n in STATIC]; full = list(range(len(NAMES))); nc = [i for i in full if NAMES[i] != "cold"]
    TS = fit(st, m0, "TS")
    ts_all = TS.predict(X[:, st], raw_score=True, num_iteration=TS.best_iteration)
    base1 = m0 + ts_all
    splits = {}
    for nm, xf_dir in (("val", XF), ("valdense", XFD), ("test", XF)):
        Xv, yv, sv, _ = load_split("val" if nm != "test" else "test", None, xf_dir)
        splits[nm] = (Xv, yv, sv)
    ho_sizes = sizes[ho_feed]; ho_off = np.r_[0, np.cumsum(ho_sizes)]
    nd = {"ho_teacher": float(ndcg_per_feed(ho_off, y[ho], zt[ho]).mean())}
    for tag, cols in (("T15", full), ("T15nc", nc)):
        m = fit(cols, base1, tag)
        r_ho = m.predict(X[ho][:, cols], raw_score=True, num_iteration=m.best_iteration)
        np.save(OUT / f"{tag}_ho.npy", r_ho.astype(np.float32))
        nd[f"ho_teacher+{tag}/a"] = float(ndcg_per_feed(ho_off, y[ho], zt[ho] + r_ho / a).mean())
        for nm, (Xv, yv, sv) in splits.items():
            r = m.predict(Xv[:, cols], raw_score=True, num_iteration=m.best_iteration)
            np.save(OUT / f"{tag}_{nm}.npy", r.astype(np.float32))
            report.setdefault("term_stats", {})[f"{tag}_{nm}"] = {"mean": float(r.mean()), "sd": float(r.std()), "sd_over_a": float(r.std() / a)}
    report["ndcg"] = nd
    (OUT / "report.json").write_text(json.dumps(report, indent=2))
    log(f"done: {json.dumps(nd)}")


if __name__ == "__main__":
    main()
