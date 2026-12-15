"""FVC1 (3.12): the best file honestfit-plus-folds5 + a linear fviews correction (FVP3: L1, the nonlinear forms add nothing).
On val the base B is the pipeline of the best file out of fold (as tools/scratch/full_fit.py): z(honest part with the honest-fit weights fitted
without the fold) + 0.5 z(the FOLD1 model that held the fold out). Logistic layer [B, fv] centred in the feed (fv = fviews.npy of the cache:
log1p of later type-1 views of the item by OTHER users in 24 h and 3 d), out of fold over the 5 user folds = the honest gain; then fitted on all
of val -> test score = B_test + (w_fv / w_B) . fv_test, B_test = submissions/honestfit-plus-folds5.parquet (centring in the feed does not change
the order). Output submissions/honestfit-plus-folds5-fv.parquet; results, repro.json and this script go to runs/fv-correct/.
FVC2 (FVC_RATE=1): the counts are divided by the density of the pool in the same window (the number of pool feeds with time in (t, t + w]:
val pool = val + test feeds, test pool = test feeds, as in future_views.py) relative to the median val window, the factor capped at 4:
test has 1.5 x the val feeds per day in its first days and its last day has the 3-day window cut by the end of the data.
Output submissions/honestfit-plus-folds5-fvrate.parquet, runs/fv-correct-rate/.

    PYTHONPATH=. python tools/scratch/fv_correct.py
    FVC_RATE=1 PYTHONPATH=. python tools/scratch/fv_correct.py
"""
import json
import os
from pathlib import Path

import numpy as np
import polars as pl
import torch

import make_submissions as ms
import repro
import train_nn
import validation

torch.set_num_threads(4)
RATE = os.environ.get("FVC_RATE") == "1"
OUT = Path("runs/fv-correct-rate" if RATE else "runs/fv-correct")
BEST = Path("submissions/honestfit-plus-folds5.parquet")
TARGET = Path(f"submissions/honestfit-plus-folds5-fv{'rate' if RATE else ''}.parquet")
HF = json.loads(Path("runs/honest-fit/result.json").read_text())["weights"]
FAM = {"ES6": ms.ES6_FT, "KD6": "nn-L-kd-s11-b8 srv-L-kd-s12-b8 nn-L-kd-s13-b8 srv-L-kd-s14-b8 nn-L-kd-s15-b8 srv-L-kd-s16-b8 nn-L-kd-s17-b8".split(),
       "KDW": ms.STUDENTS6_FT, "KDP": ms.KDP_FT, "AUX": ms.AUX_FT, "DNX": ms.DNX_FT + ["srv-L-kddnx-s34-b8-ft-e4"],
       "AXD": ["srv-L-kdaxd-s32-b8-ft-e4", "nn-L-kdaxd-s34-b8-ft-e4", "srv-L-kdaxd-s36-b8-ft-e4"]}
FOLDS = {0: "nn-L-kdaxdvf0-s32-b8", 1: "nn-L-kdaxdvf1-s32-b8", 2: "srv-L-kdaxdvf2-s32-b8", 3: "srv-L-kdaxdvf3-s32-b8", 4: "srv-L-kdaxdvf4-s32-b8"}
vf, tf = train_nn.cache_folder("val", None), train_nn.cache_folder("test", None)
runs = sorted({r for rs in FAM.values() for r in rs} | set(FOLDS.values()))
captured = repro.capture(inputs=[Path("runs") / r / "val.parquet" for r in runs] + [Path("runs/honest-fit/result.json"), BEST, vf / "fviews.npy", tf / "fviews.npy"])
captured["blobs"]["scratch/fv_correct.py"] = Path(__file__).read_bytes()
LINES, RESULT = [], {}


def say(s):
    print(s, flush=True)
    LINES.append(s)


POOL = {"val": np.sort(np.concatenate([np.load(vf / "timestamp.npy"), np.load(tf / "timestamp.npy")]).astype(np.int64)),
        "test": np.sort(np.load(tf / "timestamp.npy").astype(np.int64))}
WIN = [86400, 3 * 86400]
_vt = np.load(vf / "timestamp.npy").astype(np.int64)
REF = [float(np.median(np.searchsorted(POOL["val"], _vt + w, side="right") - np.searchsorted(POOL["val"], _vt, side="right"))) for w in WIN]


def cache_rows(folder):
    offsets, feed_id = np.load(folder / "offsets.npy"), np.load(folder / "feed_id.npy")
    fv = np.asarray(np.load(folder / "fviews.npy"), dtype=np.float64)
    if RATE:
        pool = POOL["val" if folder == vf else "test"]
        t = np.repeat(np.load(folder / "timestamp.npy").astype(np.int64), np.diff(offsets))
        for j, w in enumerate(WIN):
            n = np.searchsorted(pool, t + w, side="right") - np.searchsorted(pool, t, side="right")
            fv[:, j] = np.log1p(np.expm1(fv[:, j]) * np.minimum(REF[j] / np.maximum(n, 1), 4.0))
    return pl.DataFrame({"feed_id": np.repeat(feed_id, np.diff(offsets)), "item_id": np.load(folder / "item_id.npy").astype(np.int32),
                         "fv24": fv[:, 0], "fv3d": fv[:, 1]}).unique(["feed_id", "item_id"], keep="first")


feeds = validation.val_feeds().filter(pl.col("scored")).select("feed_id", "group", "day")
frame = validation.val_labels().select("feed_id", "item_id", "target").join(feeds.select("feed_id"), on="feed_id").sort("feed_id", "item_id")
frame = frame.join(cache_rows(vf), on=["feed_id", "item_id"], how="left")
assert frame["fv24"].null_count() == 0
fid = frame["feed_id"].to_numpy()
starts = np.flatnonzero(np.r_[True, fid[1:] != fid[:-1]])
row_feed = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(fid)]))
nrow = np.bincount(row_feed, minlength=len(starts))
tgt = frame["target"].to_numpy().astype(np.float64)
meta = pl.DataFrame({"feed_id": fid[starts]}).join(feeds, on="feed_id", how="left")
group, day = meta["group"].to_numpy(), meta["day"].cast(pl.String).to_numpy()
fold = validation.fold_of(group)
disc = 1 / np.log2(np.arange(2, 5000))
rank = np.arange(len(fid)) - starts[row_feed]
ideal = np.bincount(row_feed, tgt[np.lexsort((-tgt, row_feed))] * disc[rank], len(starts))


def ndcg(score):
    order = np.lexsort((tgt, -score, row_feed))
    got = np.bincount(row_feed, tgt[order] * disc[rank], len(starts))
    return np.where(ideal > 0, got / np.where(ideal > 0, ideal, 1), 0.0)


def zv(v):
    d = v - (np.bincount(row_feed, v, len(starts)) / nrow)[row_feed]
    return d / (np.sqrt(np.bincount(row_feed, d * d, len(starts)) / np.maximum(nrow - 1, 1))[row_feed] + 1e-6)


def centre(x):
    return x - (np.stack([np.bincount(row_feed, x[:, j], len(starts)) for j in range(x.shape[1])], axis=1) / nrow[:, None])[row_feed]


def zrun(r):
    df = pl.read_parquet(Path("runs") / r / "val.parquet").group_by("feed_id", "item_id").agg(pl.col("score").first().cast(pl.Float64))
    t = frame.select("feed_id", "item_id").join(df, on=["feed_id", "item_id"], how="left")
    assert t["score"].null_count() == 0, r
    return zv(t["score"].to_numpy().astype(np.float64))


Zv = {r: zrun(r) for r in runs}
F = {f: np.mean([Zv[r] for r in rs], axis=0) for f, rs in FAM.items()}
B = np.zeros(len(fid))
for k in range(5):
    w = HF["folds"][k]
    rows = (fold == k)[row_feed]
    B[rows] = (zv(sum(w[f] * F[f] for f in FAM if w.get(f, 0) > 0)) + 0.5 * zv(Zv[FOLDS[k]]))[rows]
fv = frame.select("fv24", "fv3d").to_numpy().astype(np.float64)
X = np.concatenate([centre(B[:, None]), centre(fv)], axis=1)


def logistic(train_rows):
    Xt, y = torch.tensor(X, dtype=torch.float32), torch.tensor(tgt, dtype=torch.float32)
    w = torch.zeros(X.shape[1], requires_grad=True)
    b = torch.tensor([-3.5], requires_grad=True)
    m = torch.tensor(train_rows)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=80, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(Xt[m] @ w + b, y[m]) + 1e-4 * (w ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return w.detach().numpy().astype(np.float64)


def rep(name, a, b):
    m, e = validation.mean_se(a - b, group)
    p = [float((a - b)[day == d].mean()) for d in ("2026-09-22", "2026-09-24")]
    RESULT[name] = {"ndcg": float(a.mean()), "diff": float(m), "se": float(e), "days": p}
    say(f"{name:58s} {a.mean():.5f}  {m:+.5f} ± {e:.5f} (22.09 {p[0]:+.5f}, 24.09 {p[1]:+.5f})")


n_b = ndcg(B)
say(f"base B (best-file pipeline, out of fold): {n_b.mean():.5f}")
oof = np.zeros(len(fid))
ratios = []
for k in range(5):
    w = logistic((fold != k)[row_feed])
    r = w[1:] / w[0]
    ratios.append(r.tolist())
    rows = (fold == k)[row_feed]
    oof[rows] = (B + fv @ r)[rows]
    say(f"  fold {k}: fv weights relative to B: 24h {r[0]:+.4f}, 3d {r[1]:+.4f}")
rep("B + fv correction, OUT OF FOLD vs B", ndcg(oof), n_b)
w = logistic(np.ones(len(fid), bool))
ratio = w[1:] / w[0]
rep("B + fv correction, weights on all val (in-sample) vs B", ndcg(B + fv @ ratio), n_b)
say(f"final fv weights relative to B: 24h {ratio[0]:+.4f}, 3d {ratio[1]:+.4f}")
RESULT["ratio_folds"], RESULT["ratio_final"] = ratios, ratio.tolist()
# test
best = pl.read_parquet(BEST).select("feed_id", "item_id", pl.col("score").cast(pl.Float64))
t = best.join(cache_rows(tf), on=["feed_id", "item_id"], how="left")
assert t.height == best.height and t["fv24"].null_count() == 0
score = t["score"].to_numpy() + t.select("fv24", "fv3d").to_numpy().astype(np.float64) @ ratio
out = t.select("feed_id", "item_id").with_columns(pl.Series("score", score.astype(np.float32)))
out.write_parquet(f"{TARGET}.partial", compression="zstd")
os.replace(f"{TARGET}.partial", TARGET)
j = out.join(best, on=["feed_id", "item_id"]).with_columns(pl.col("score").rank().over("feed_id").alias("r1"), pl.col("score_right").rank().over("feed_id").alias("r2"))
rc = j.select(pl.corr("r1", "r2")).item()
RESULT["test_rank_corr_with_best"] = rc
say(f"test file {TARGET}: {out.height} rows, share of test candidates with a later view 24h {float((t['fv24'] > 0).mean()):.4f} (val {float((frame['fv24'] > 0).mean()):.4f}); rank corr with the best file {rc:.5f}")
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "result.txt").write_text("\n".join(LINES) + "\n")
(OUT / "result.json").write_text(json.dumps(RESULT, indent=1) + "\n")
repro.write(OUT, captured, result=RESULT)
say(f"saved -> {OUT}")
