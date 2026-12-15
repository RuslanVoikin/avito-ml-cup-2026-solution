"""Blend builder for the polish line (23.11): make_share_probe.py (124's exact pipeline emulator, blendlib) plus an optional
--no-gb (drop the GBDT slot for short histories, as make_nogb_probe.py) and an optional --stage DIR (copy submission.parquet there).

    .venv/bin/python -I runs/agents/main/session_1122/make_blend_v2.py OUT_DIR "HEADS=0.2:nn-701,nn-702" "S31=0.4:nn-703,..." ... [--no-gb] [--no-write] [--stage DIR]

Each FAMILY=share:member,... gets equal member weights inside, shares normalised to 1. Everything outside the member average (post terms with
halfpop, exposure, T15s, T15n increment, leak rows) is 124's. Prints the val read against 124 (NDCG, both halves, log-rank t, Tue / Thu), the
public contrast se, the test top-1 change and the within-feed corr with 124. Reproduces 124 exactly from its own members (checked 23.11)."""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/work/avito_ml_cup/runs/agents/research_1119"); sys.path.insert(0, "/work/avito_ml_cup/src")
import blendlib as bl  # noqa: E402
from avito.io import Split  # noqa: E402
from avito.metric import ndcg_per_feed  # noqa: E402
from avito.submit import rank_scores, write_submission  # noqa: E402

argv = sys.argv[1:]
write = "--no-write" not in argv; no_gb = "--no-gb" in argv
stage = Path(argv[argv.index("--stage") + 1]) if "--stage" in argv else None
pos = [a for i, a in enumerate(argv) if not a.startswith("--") and not (i > 0 and argv[i - 1] == "--stage")]
out_dir = Path(pos[0]); spec = {}
for a in pos[1:]:
    fam, rest = a.split("=", 1); share, members = rest.split(":", 1); spec[fam] = (float(share), members.split(","))
total = sum(s for s, _ in spec.values()); weights = {}
for fam, (share, members) in spec.items():
    for m in members:
        weights[m] = weights.get(m, 0.0) + share / total / len(members)
extra = [m for m in weights if not any(m in f for f in bl.FAMILIES.values())]


def build(D):
    if not no_gb:
        return D.final(weights)
    g = np.zeros(len(D.feed))
    for m, w in weights.items():
        g += w * D.z[m]
    return D.within_z(D.feed_z(g)) + D.rest


V = bl.SplitData("val", extra); y = np.load(f"{bl.R}/data/compact/val/cand_target.npy").astype(np.float64); n = V.n; even = np.arange(n) % 2 == 0
ts = np.load(f"{bl.R}/data/compact/val/timestamp.npy").astype(np.int64); day = (ts + 3 * 3600) // 86400 - (ts.min() + 3 * 3600) // 86400
sv = build(V); nd0 = ndcg_per_feed(V.off, y, V.final124); nd1 = ndcg_per_feed(V.off, y, sv); d = nd1 - nd0
dl = bl.log_rank(V, y, sv) - bl.log_rank(V, y, V.final124)
print(f"{out_dir.name}{' (no GBDT slot)' if no_gb else ''}: val {nd1.mean():.5f} vs 124 {nd0.mean():.5f}: {d.mean():+.5f} ± {d.std() / np.sqrt(n):.5f} "
      f"(even {d[even].mean():+.5f}, odd {d[~even].mean():+.5f}; Tue {d[day == 0].mean():+.5f}, Thu {d[day == 2].mean():+.5f}; "
      f"log-rank t {dl.mean() / (dl.std() / np.sqrt(n) + 1e-12):+.2f}) | public contrast se {d.std() / np.sqrt(8578):.5f}")
del V
T = bl.SplitData("test", extra); st = build(T)
top0 = np.lexsort((-T.final124, T.feed))[T.off[:-1]]; top1 = np.lexsort((-st, T.feed))[T.off[:-1]]
print(f"  test: top-1 changed in {np.mean(top0 != top1) * 100:.1f} % of feeds; within-feed corr with 124 {np.corrcoef(T.within_z(T.final124), T.within_z(st))[0, 1]:.4f}")
if write:
    out_dir.mkdir(parents=True, exist_ok=False)
    np.save(out_dir / "val_scores.npy", sv.astype(np.float32)); np.save(out_dir / "test_scores.npy", st.astype(np.float32))
    (out_dir / "run.json").write_text(json.dumps({"src": "runs/blend-124-123-halfpop", "tool": "runs/agents/main/session_1122/make_blend_v2.py",
                                                  "families": {f: {"share": s / total, "members": m} for f, (s, m) in spec.items()},
                                                  "no_gbdt_slot": no_gb, "val": float(nd1.mean()), "val_vs_124": float(d.mean()),
                                                  "public_contrast_se": float(d.std() / np.sqrt(8578))}, indent=1) + "\n")
    test = Split(f"{bl.R}/data/compact/test")
    write_submission(np.repeat(np.asarray(test.feed_id), np.diff(T.off)), np.asarray(test.cand_item), rank_scores(T.off, st),
                     out_dir / "submission.parquet", Path(f"{bl.R}/sample_submission.parquet"))
    import hashlib
    md5 = hashlib.md5(open(out_dir / "submission.parquet", "rb").read()).hexdigest()[:8]
    print(f"  written {out_dir / 'submission.parquet'} md5 {md5}")
    if stage is not None:
        stage.mkdir(parents=True, exist_ok=True); shutil.copy(out_dir / "submission.parquet", stage / f"{out_dir.name}.parquet")
        print(f"  staged {stage / (out_dir.name + '.parquet')}")
