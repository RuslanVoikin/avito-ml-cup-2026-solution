"""#79 of 11-16 (replaces c6): c9 with the train-fitted T15 term INSTEAD of the hand f5 rule.
    .venv/bin/python -I runs/proposals/make_c9t15.py [SRC=runs/blend-66-c9-full] [OUT=runs/blend-66-c9-t15] [SCALE=1] [DST]
SCALE < 1 for blends with f5-input members (11-17 n1t: 11/13): score = src - SCALE * rule + SCALE * T15 / a; DST = the candidates
file to write (default runs/submit/candidates_1116/7_blend-66-c9-t15.parquet; "-" = none).
T15 = binary LightGBM residual over the calibrated teacher16 (+ static corrections) on randomized train feeds, test-faithful f5
inputs, no val labels (runs/proposals/d15t/build_d15t.py, box /workspace/d15t). Pre-specified form (fixed before its val was read):
score = c9 - rule + T15 / a, a = the teacher calibration slope (report.json); rule = B's hand rule (+0.2 up / -0.05 down / -0.45
frozen / +0.3 short-up) recomputed by scripts/apply_item_dynamics.dynamics_term (checked against B's own base -> dyn difference).
Writes OUT/{val,test}_scores.npy, val_ndcg_per_feed.npy, run.json, submission.parquet and runs/submit/candidates_1116/7_blend-66-c9-t15.parquet.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
from apply_item_dynamics import dynamics_term  # noqa: E402
from avito.io import Split  # noqa: E402
from avito.metric import ndcg_per_feed  # noqa: E402
from avito.submit import rank_scores, write_submission  # noqa: E402

src = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/blend-66-c9-full"); out = Path(sys.argv[2] if len(sys.argv) > 2 else "runs/blend-66-c9-t15")
scale = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
dst_name = sys.argv[4] if len(sys.argv) > 4 else "runs/submit/candidates_1116/7_blend-66-c9-t15.parquet"
D = Path("runs/proposals/d15t/out"); a = json.loads((D / "report.json").read_text())["calibration"]["a"]
# term model: T15s since 11-15 ~12:35 UTC (simpler second stage; passed the pre-registered rule vs T15: plain +0.00021, dense +0.00074);
# TERM_TAG=T15 env for the original
TERM = __import__("os").environ.get("TERM_TAG", "T15s")
val, test = Split("data/compact/val"), Split("data/compact/test")
voff, toff = np.asarray(val.cand_off), np.asarray(test.cand_off); y = np.asarray(val.cand_target).astype(np.float64)
rule_v, _ = dynamics_term(val, 0.2, -0.05, -0.45, 0.3); rule_t, _ = dynamics_term(test, 0.2, -0.05, -0.45, 0.3)
# the rule as B applied it (base -> dyn), to be sure the subtraction removes exactly what the recipe added. The two blends are in the archive of
# part 1 only; without them the same is checked on the blends of this run by repro/check_f5_rule.py
B45 = [Path(f"runs/blend-45-b-multi-hyb20-x-{k}/val_scores.npy") for k in ("dyn", "base")]
if all(p.exists() for p in B45):
    chk = np.load(B45[0]).astype(np.float64) - np.load(B45[1]).astype(np.float64)
    assert np.abs(chk - rule_v).max() < 1e-4, np.abs(chk - rule_v).max()
tv = np.load(D / f"{TERM}_val.npy").astype(np.float64) / a; tt = np.load(D / f"{TERM}_test.npy").astype(np.float64) / a
sv = np.load(src / "val_scores.npy").astype(np.float64); st = np.load(src / "test_scores.npy").astype(np.float64)
assert len(sv) == len(tv) == len(rule_v) and len(st) == len(tt) == len(rule_t)
nv, nt = sv + scale * (tv - rule_v), st + scale * (tt - rule_t)
assert not out.exists(), out
out.mkdir(parents=True)
before, after = ndcg_per_feed(voff, y, sv), ndcg_per_feed(voff, y, nv)
np.save(out / "val_scores.npy", nv.astype(np.float32)); np.save(out / "test_scores.npy", nt.astype(np.float32)); np.save(out / "val_ndcg_per_feed.npy", after)
write_submission(np.repeat(np.asarray(test.feed_id), np.diff(toff)), np.asarray(test.cand_item), rank_scores(toff, nt), out / "submission.parquet",
                 Path("sample_submission.parquet"))
d = after - before
rep = {"val": float(after.mean()), "base": str(src), "val_base": float(before.mean()), "delta": float(d.mean()), "delta_se": float(d.std() / np.sqrt(len(d))),
       "term": f"{TERM} / a instead of the hand rule (runs/proposals/d15t/out)", "a": a, "scale": scale}
(out / "run.json").write_text(json.dumps(rep, indent=2) + "\n")
print(json.dumps(rep))
if __import__("os").environ.get("DRY") != "1" and dst_name != "-":   # DRY=1: test run on another blend, no copy into the candidates
    dst = Path(dst_name); dst.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(out / "submission.parquet", dst); print("copied to", dst)
