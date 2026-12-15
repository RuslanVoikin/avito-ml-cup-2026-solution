"""research_1123 (07.12): compare predictions re-computed from saved snapshot weights with the predictions stored by the training run.
For every member found in --rescored (<DIR>/<member>-snap/{val,test}_scores.npy, the output of scripts/rescore_nn.py --snap-states 6)
the stored file is <--stored>/<member>/{val,test}_scores_snap.npy.  Prints within-feed correlation, share of feeds whose first place
changed and (val) the NDCG of both; ends with PASS / FAIL.
    python -I twins_check_compare.py --rescored /workspace/zz_twins_check --stored runs/s86_twins --root /workspace/avito
PASS = every member and split: corr >= 0.99999, first place changed in <= 0.5 % of feeds, |val NDCG difference| <= 0.0003.
"""
import argparse
import os
import sys

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--rescored", required=True); ap.add_argument("--stored", required=True); ap.add_argument("--root", default=".")
ap.add_argument("--expect", type=int, default=36, help="number of members that must be present")
a = ap.parse_args()
sys.path.insert(0, os.path.join(a.root, "src"))
from avito.metric import ndcg_per_feed  # noqa: E402

geo = {}
for split in ("val", "test"):
    off = np.load(os.path.join(a.root, f"data/compact/{split}/cand_off.npy")).astype(np.int64)
    geo[split] = (off, np.repeat(np.arange(len(off) - 1), np.diff(off)))
y = np.load(os.path.join(a.root, "data/compact/val/cand_target.npy")).astype(np.float64)


def z(x, off, feed):
    x = x.astype(np.float64); n = len(off) - 1; cnt = np.diff(off); c = x - (np.bincount(feed, x, n) / cnt)[feed]
    return c / (np.sqrt(np.bincount(feed, c * c, n) / cnt)[feed] + 1e-9)


members = sorted(d[:-5] for d in os.listdir(a.rescored) if d.endswith("-snap") and os.path.isdir(os.path.join(a.rescored, d)))
bad = 0; done = 0
for m in members:
    line = []
    for split in ("val", "test"):
        fa, fb = os.path.join(a.rescored, f"{m}-snap", f"{split}_scores.npy"), os.path.join(a.stored, m, f"{split}_scores_snap.npy")
        if not (os.path.exists(fa) and os.path.exists(fb)):
            line.append(f"{split}: MISSING ({'rescored' if not os.path.exists(fa) else 'stored'})"); bad += 1; continue
        x, s = np.load(fa), np.load(fb); off, feed = geo[split]
        if x.shape != s.shape:
            line.append(f"{split}: SHAPE {x.shape} vs {s.shape}"); bad += 1; continue
        zx, zs = z(x, off, feed), z(s, off, feed); n = len(off) - 1
        corr = float(np.mean(np.bincount(feed, zx * zs, n) / np.diff(off)))
        top = lambda v: np.lexsort((-v, feed))[off[:-1]]  # noqa: E731
        ch = float(np.mean(top(zx) != top(zs))); ok = corr >= 0.99999 and ch <= 0.005
        txt = f"{split}: corr {corr:.6f}, first place changed {ch * 100:.2f} %, identical {bool(np.array_equal(x, s))}"
        if split == "val":
            nx, ns = float(ndcg_per_feed(off, y, x.astype(np.float64)).mean()), float(ndcg_per_feed(off, y, s.astype(np.float64)).mean())
            txt += f", NDCG {nx:.5f} vs stored {ns:.5f} ({nx - ns:+.5f})"; ok = ok and abs(nx - ns) <= 0.0003
        line.append(txt + ("" if ok else "  <-- OUT OF TOLERANCE")); bad += 0 if ok else 1
    done += 1
    print(f"CMP {m}: " + " | ".join(line), flush=True)
if done != a.expect:
    print(f"members compared: {done}, expected {a.expect}"); bad += 1
print("TWINS CHECK PASS" if bad == 0 else f"TWINS CHECK FAIL: {bad} problem(s)")
sys.exit(0 if bad == 0 else 1)
