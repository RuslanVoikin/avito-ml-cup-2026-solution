"""HF1 (1.12).
Weights of the honest families (no val labels in any member's training; fine-tune files out of fold on val, full-val fine-tune files on test)
fitted by coordinate ascent on the grid; honesty of the fit: 5 folds of users (validation.fold_of), every feed is scored with weights fitted
WITHOUT its users (out-of-fold NDCG), against the fixed weights of HS1 (honest-ft-h4) and against equal weights. The final weights are fitted
on all of val; the test file is the weighted sum of the within-feed z of the members' test files (make_submissions.run).
Families (ft files where a member has them): ES6 8 seeds, KD6 7 students (plain, no ft), KDW 6 students, KDP 2, AUX 2 (head), DNX 2, AXD 3 (head + DNX).
Results, repro.json and this script go to runs/honest-fit/; the test file to submissions/honest-ft-fit.parquet.

    PYTHONPATH=. python tools/scratch/honest_fit.py
"""
import json
import os
from pathlib import Path

import numpy as np
import polars as pl

import make_submissions as ms
import repro
import validation

import os
TAG = os.environ.get("HF_TAG", "")  # "2": the second fit with the 4th AXD1 member (the future-views student), 2.12
OUT = Path("runs/honest-fit" + TAG)
FAM = {
    "ES6": ms.ES6_FT,
    "KD6": "nn-L-kd-s11-b8 srv-L-kd-s12-b8 nn-L-kd-s13-b8 srv-L-kd-s14-b8 nn-L-kd-s15-b8 srv-L-kd-s16-b8 nn-L-kd-s17-b8".split(),
    "KDW": ms.STUDENTS6_FT, "KDP": ms.KDP_FT, "AUX": ms.AUX_FT,
    "DNX": ms.DNX_FT + ["srv-L-kddnx-s34-b8-ft-e4"],
    "AXD": ["srv-L-kdaxd-s32-b8-ft-e4", "nn-L-kdaxd-s34-b8-ft-e4", "srv-L-kdaxd-s36-b8-ft-e4"] + (["srv-L-kdaxdfv-s32-b8-ft-e4"] if TAG == "2" else []),
}
FIXED = {"ES6": 1.0, "KD6": 0.0, "KDW": 1.5, "KDP": 0.75, "AUX": 1.5, "DNX": 1.0, "AXD": 0.0}  # HS1 (honest-ft-h4)
GRID = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0]
runs = sorted({r for rs in FAM.values() for r in rs})
captured = repro.capture(inputs=[Path("runs") / r / f for r in runs for f in ("val.parquet", "submission.parquet", "run.json")])
captured["blobs"]["scratch/honest_fit.py"] = Path(__file__).read_bytes()
LINES, RESULT = [], {}


def say(s):
    print(s, flush=True)
    LINES.append(s)


for run in runs:  # no member trained on val labels (fine-tune files are out of fold on val)
    c = json.loads((Path("runs") / run / "run.json").read_text())
    if c.get("engine") != "nn-finetune":
        assert c.get("val_fold") in (None, -1) and not (c.get("teacher_val_weight") or 0), run

feeds = validation.val_feeds().filter(pl.col("scored")).select("feed_id", "group", "day")
frame = validation.val_labels().select("feed_id", "item_id", "target").join(feeds.select("feed_id"), on="feed_id").sort("feed_id", "item_id")
fid = frame["feed_id"].to_numpy()
starts = np.flatnonzero(np.r_[True, fid[1:] != fid[:-1]])
sizes = np.diff(np.r_[starts, len(fid)])
row_feed = np.repeat(np.arange(len(starts)), sizes)
tgt = frame["target"].to_numpy().astype(np.float64)
meta = pl.DataFrame({"feed_id": fid[starts]}).join(feeds, on="feed_id", how="left")
group, day = meta["group"].to_numpy(), meta["day"].cast(pl.String).to_numpy()
fold = validation.fold_of(group)
disc = 1 / np.log2(np.arange(2, 5000))
rank_in_feed = np.arange(len(fid)) - starts[row_feed]
ideal = np.bincount(row_feed, tgt * 0 + 0, len(starts))
srt = np.lexsort((-tgt, row_feed))
ideal = np.bincount(row_feed, tgt[srt] * disc[rank_in_feed], len(starts))


def ndcg(score):
    """Per-feed NDCG, vectorised; ties are broken against the positives as in the metric (negatives first)."""
    order = np.lexsort((tgt, -score, row_feed))  # by feed, score desc, among equal scores the negatives (target 0) first
    got = np.bincount(row_feed, tgt[order] * disc[rank_in_feed], len(starts))
    return np.where(ideal > 0, got / np.where(ideal > 0, ideal, 1), 0.0)


def zrows(df):
    t = frame.select("feed_id", "item_id").join(df, on=["feed_id", "item_id"], how="left")
    assert t["score"].null_count() == 0
    v = t["score"].to_numpy().astype(np.float64)
    n = np.bincount(row_feed, minlength=len(starts))
    m = np.bincount(row_feed, v, len(starts)) / n
    d = v - m[row_feed]
    return d / (np.sqrt(np.bincount(row_feed, d * d, len(starts)) / np.maximum(n - 1, 1))[row_feed] + 1e-6)


Zv = {r: zrows(pl.read_parquet(Path("runs") / r / "val.parquet").group_by("feed_id", "item_id").agg(pl.col("score").first().cast(pl.Float64))) for r in runs}
F = {f: np.mean([Zv[r] for r in rs], axis=0) for f, rs in FAM.items()}
names = list(F)
combo = lambda w: sum(w[f] * F[f] for f in names)
# the vectorised metric against the scored one used everywhere else
check = ndcg(combo(FIXED)).mean()
ref = validation.scored_ndcg(frame.with_columns(pl.Series("score", combo(FIXED))).select("feed_id", "item_id", "target", "score"))
assert abs(check - ref) < 2e-5, (check, ref)
say(f"metric check: vectorised {check:.5f} = validation.scored_ndcg {ref:.5f} (HS1 weights)")


def fit(feed_mask):
    rows = feed_mask[row_feed]
    w = dict(FIXED)
    cache = {}

    def val_of(w):
        key = tuple(w[f] for f in names)
        if key not in cache:
            cache[key] = ndcg(combo(w))[feed_mask].mean() if sum(key) > 0 else -1
        return cache[key]
    best = val_of(w)
    for _ in range(5):
        changed = False
        for f in names:
            for g in GRID:
                trial = dict(w, **{f: g})
                v = val_of(trial)
                if v > best + 1e-7:
                    best, w, changed = v, trial, True
        if not changed:
            break
    return w


oof = np.zeros(len(fid))
fold_w = []
for k in range(int(fold.max()) + 1):
    w = fit(fold != k)
    fold_w.append(w)
    rows = (fold == k)[row_feed]
    oof[rows] = combo(w)[rows]
    say(f"fold {k}: " + ", ".join(f"{f} {w[f]:g}" for f in names))
n_oof, n_fix, n_eq = ndcg(oof), ndcg(combo(FIXED)), ndcg(combo({f: 1.0 for f in names}))


def rep(name, a, b):
    m, e = validation.mean_se(a - b, group)
    p = [float((a - b)[day == d].mean()) for d in ("2026-09-22", "2026-09-24")]
    RESULT[name] = {"ndcg": float(a.mean()), "diff": float(m), "se": float(e), "days": p}
    say(f"{name:62s} {a.mean():.5f}  {m:+.5f} ± {e:.5f} (22.09 {p[0]:+.5f}, 24.09 {p[1]:+.5f})")


say(f"fixed HS1 weights {n_fix.mean():.5f}; equal weights {n_eq.mean():.5f}")
rep("fitted weights OUT OF FOLD vs HS1 fixed weights", n_oof, n_fix)
rep("fitted weights OUT OF FOLD vs equal weights", n_oof, n_eq)
final = fit(np.ones(len(starts), bool))
n_fin = ndcg(combo(final))
rep("final weights (fitted on all val, in-sample) vs HS1", n_fin, n_fix)
say("final weights: " + ", ".join(f"{f} {final[f]:g}" for f in names))
# the stability of the weights: the share of folds in which a family is used at all
RESULT["weights"] = {"final": final, "folds": fold_w, "fixed": FIXED}
for f in names:
    say(f"  {f}: final {final[f]:g}, per fold {[w[f] for w in fold_w]}")
# test file
zt = {r: ms.run(r).sort("feed_id", "item_id") for r in runs}
keys = zt[runs[0]].select("feed_id", "item_id")
assert all(z.select("feed_id", "item_id").equals(keys) for z in zt.values())
total = sum(final[f] * np.mean([zt[r]["z"].to_numpy() for r in rs], axis=0) for f, rs in FAM.items())
out = keys.with_columns(pl.Series("score", total.astype(np.float32)))
target = Path(f"submissions/honest-ft-fit{TAG}.parquet")
out.write_parquet(f"{target}.partial", compression="zstd")
os.replace(f"{target}.partial", target)
say(f"test file {target}: {out.height} rows")
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "result.txt").write_text("\n".join(LINES) + "\n")
(OUT / "result.json").write_text(json.dumps(RESULT, indent=1) + "\n")
repro.write(OUT, captured, result=RESULT)
