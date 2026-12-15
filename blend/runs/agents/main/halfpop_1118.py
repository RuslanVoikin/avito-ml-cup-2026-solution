"""Combined 'halve the popularity post terms' variant of 93 (2026-11-18 ~15:39 MSK). Structural hypothesis: views / it_ctr / fp were
tuned on f5-BLIND bases; f5-aware students already carry item popularity (f5 level / dynamics, hist-later), so the old weights double
count. Variant H = 93 - 0.015 z(views) - 0.01 z(it_ctr) - 0.02 z(fp) (all exactly additive). Val read + public se; writes test scores
and a submission (leak rows stay on top: all terms are O(1) z-scores, leak rows carry +100) to runs/blend-113-93-halfpop."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts"); sys.path.insert(0, "runs/agents/newlist_1116")
from avito.metric import ndcg_per_feed  # noqa: E402
from avito.submit import rank_scores, write_submission  # noqa: E402
from common import load_split  # noqa: E402

spec = importlib.util.spec_from_file_location("post16", "jobs/local/post16.py"); p16 = importlib.util.module_from_spec(spec); spec.loader.exec_module(p16)
# usage: halfpop_1118.py [SRC_DIR OUT_DIR]  (default: 93 -> blend-113-93-halfpop); SRC must be a c89n-pipeline blend (post16 weights
# views 0.03 / it_ctr 0.02 / fp 0.04), e.g. runs/blend-96-93-s33c-c89n runs/blend-114-96-halfpop
B = Path(sys.argv[1] if len(sys.argv) > 2 else "runs/blend-93-latest-f5rho-c89n"); OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "runs/blend-113-93-halfpop")
V, Tt = load_split("val"), load_split("test")
voff, toff = np.asarray(V["off"]).astype(np.int64), np.asarray(Tt["off"]).astype(np.int64)
y = np.asarray(V["y"]).astype(np.float64)
TV, TT = p16.terms("val", voff), p16.terms("test", toff)
dV = -0.015 * TV["views"] - 0.01 * TV["ctr"] - 0.02 * TV["fp"]; dT = -0.015 * TT["views"] - 0.01 * TT["ctr"] - 0.02 * TT["fp"]
sv, st = np.load(B / "val_scores.npy").astype(np.float64), np.load(B / "test_scores.npy").astype(np.float64)
v, t = sv + dV, st + dT
n = len(voff) - 1; cnt = np.diff(voff); feed = np.repeat(np.arange(n), cnt); npos = np.maximum(np.bincount(feed, y, n), 1)
wd = ((np.asarray(V["split"].timestamp).astype(np.int64) + 3 * 3600) // 86400 + 3) % 7


def per_feed(s):
    o = np.lexsort((-s, feed)); r = np.empty(len(s)); r[o] = np.arange(len(s)) - voff[:-1][feed[o]]
    return ndcg_per_feed(voff, y, s), np.bincount(feed, y * -np.log1p(r), n) / npos


nd0, lr0 = per_feed(sv); nd1, lr1 = per_feed(v); dn, dl = nd1 - nd0, lr1 - lr0
for lab, m in (("all", np.ones(n, bool)), ("Tue", wd == 1), ("Thu", wd == 3), ("even", np.arange(n) % 2 == 0), ("odd", np.arange(n) % 2 == 1)):
    print(f"H - 93 {lab:4s}: NDCG {dn[m].mean() * 1e4:+5.2f}e-4 ± {dn[m].std() / np.sqrt(m.sum()) * 1e4:4.2f} (lr t {dl[m].mean() / (dl[m].std() / np.sqrt(m.sum())):+.2f})")
print(f"public contrast se {dn.std() / np.sqrt(8578) * 1e4:.2f}e-4; val {nd1.mean():.5f} vs 93 {nd0.mean():.5f}")
lead = st > 50
print(f"leak rows: {int(lead.sum())}; still on top: {bool((t[lead] > 50).all())}")
OUT.mkdir(parents=True, exist_ok=True)
np.save(OUT / "val_scores.npy", v.astype(np.float32)); np.save(OUT / "test_scores.npy", t.astype(np.float32))
(OUT / "run.json").write_text(json.dumps({"src": str(B), "change": "views 0.03->0.015, it_ctr 0.02->0.01, fp 0.04->0.02 (additive)", "val": float(nd1.mean())}) + "\n")
test = Tt["split"]
write_submission(np.repeat(np.asarray(test.feed_id), np.diff(toff)), np.asarray(test.cand_item), rank_scores(toff, t), OUT / "submission.parquet",
                 Path("sample_submission.parquet"))
print("written", OUT / "submission.parquet")
