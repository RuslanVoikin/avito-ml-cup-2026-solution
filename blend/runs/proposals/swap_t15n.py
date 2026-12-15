"""Swap the f5 term T15s for T15n in a finished blend (2026-11-16; closure_audit_1116's reopening of T15n =
T15s + 4 next-appearance columns: R3-ho +0.00060, t 2.65; val is blind to next appearances because of its empty Wednesday).
    .venv/bin/python -I runs/proposals/swap_t15n.py SRC OUT --s S [--pc 0.0]
score = SRC - S * T15s / a + S * T15n / a  (+ pc * [post-cutoff row]); S = the scale SRC was built with (5/7 for #79).
Writes OUT/{val,test}_scores.npy, run.json, submission.parquet; checks keys / leak rows on top."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, "runs/agents/newlist_1116")
sys.path.insert(0, "scripts")
from common import load_split  # noqa: E402
from avito.metric import ndcg_per_feed  # noqa: E402
from avito.submit import rank_scores, write_submission  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("src"); ap.add_argument("out"); ap.add_argument("--s", type=float, required=True)
ap.add_argument("--pc", type=float, default=0.0)
ap.add_argument("--gated", action="store_true", help="T15n only on rows whose f5 changed at the next appearance (own-split pool), T15s elsewhere")
a = ap.parse_args(); src, out = Path(a.src), Path(a.out); out.mkdir(parents=True, exist_ok=True)
A = json.loads(Path("runs/proposals/d15t/out/report.json").read_text())["calibration"]["a"]
D = Path("runs/proposals/d15t/out")
V, T = load_split("val"), load_split("test")
SHIFT = 33


def next_change(split):
    """rows whose f5 changed at the item's NEXT appearance in the same split (as build_d15t_v8.nxt with the own-split pool)"""
    d = Path("data/compact") / split; off = np.load(d / "cand_off.npy").astype(np.int64); sz = np.diff(off)
    item = np.load(d / "cand_item.npy").astype(np.int64); f5 = np.load(d / "cand_f.npy", mmap_mode="r")[:, 4].astype(np.float32)
    t = np.repeat(np.load(d / "timestamp.npy").astype(np.int64), sz); end = int(t.max())
    o = np.lexsort((t, item)); pk = (item[o] << SHIFT) | t[o]; pf = f5[o]; base = item << SHIFT
    lo = np.searchsorted(pk, base | t, side="right"); hi = np.searchsorted(pk, base | np.minimum(end, (1 << SHIFT) - 1), side="right")
    has = hi > lo; k = np.minimum(lo, len(pk) - 1); dlt = np.where(has, pf[k] - f5, 0.0)
    return has & (dlt != 0)


res = {}
for split, S in (("val", V), ("test", T)):
    base = np.load(src / f"{split}_scores.npy").astype(np.float64)
    ts, tn = np.load(D / f"T15s_{split}.npy").astype(np.float64), np.load(D / f"T15n_{split}.npy").astype(np.float64)
    assert len(ts) == len(tn) == len(base), (split, len(ts), len(tn), len(base))
    if a.gated:
        chg = next_change(split); tn = np.where(chg, tn, ts); print(f"{split}: rows with an f5 change at the next appearance {chg.mean():.4f}")
    res[split] = base - a.s * ts / A + a.s * tn / A + a.pc * S["pc"]
    np.save(out / f"{split}_scores.npy", res[split].astype(np.float32))
v0 = ndcg_per_feed(V["off"], V["y"], np.load(src / "val_scores.npy").astype(np.float64)).mean(); v1 = ndcg_per_feed(V["off"], V["y"], res["val"]).mean()
(out / "run.json").write_text(json.dumps({"val": float(v1), "val_src": float(v0), "delta": float(v1 - v0), "src": str(src), "s": a.s, "pc": a.pc,
                                           "term": "src - s*T15s/a + s*T15n/a (+ pc*[post-cutoff])", "a": A}, indent=1) + "\n")
test = T["split"]; toff = T["off"]; nt = res["test"]
write_submission(np.repeat(np.asarray(test.feed_id), np.diff(toff)), np.asarray(test.cand_item), rank_scores(toff, nt), out / "submission.parquet",
                 Path("sample_submission.parquet"))
n = len(toff) - 1; feed = np.repeat(np.arange(n), np.diff(toff))
c1 = pl.read_parquet("data/features/test_c1.parquet", columns=["leak_later"])["leak_later"].to_numpy() > 0; f = np.unique(feed[c1])
lo = np.full(n, np.inf); np.minimum.at(lo, feed[c1], nt[c1]); hi = np.full(n, -np.inf); np.maximum.at(hi, feed[~c1], nt[~c1])
print(f"{out}: val {v1:.5f} (src {v0:.5f}, {v1 - v0:+.5f}); leak rows on top {bool(np.all(lo[f] > hi[f]))}")
