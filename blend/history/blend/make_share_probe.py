"""Build a share-shifted variant of blend 124 (#114) with the exact pipeline emulator (blendlib.py): the member average is
recomputed for the given family member lists and shares, everything else (GBDT slot for short histories, post terms with
halfpop, exposure, T15s, T15n increment, leak rows) is taken from 124 unchanged.

    .venv/bin/python -I runs/agents/research_1119/make_share_probe.py OUT_DIR "HEADS=0.2667:nn-292,nn-294" "S31=0.5333:nn-331,nn-332,nn-333,nn-334" \
        "F5R=0.1:nn-311,nn-313" "F5N=0.1:nn-312,nn-314,nn-401,nn-402,nn-403,nn-404" [--no-write]

Each argument is FAMILY=share:member,member,... (equal weights inside a family; shares are normalised to 1; a family may
be omitted). Members need runs/remote/<member>-snap/{val,test}_scores.npy. Prints the val read against 124 (NDCG with both
halves, log-rank t), the public contrast se, the share of test feeds whose top-1 changes and the seed-noise variance of the
blend; writes val_scores.npy / test_scores.npy / run.json / submission.parquet into OUT_DIR (unless --no-write).
Checked: reproduces 124 exactly from its own member list and blend 113 (ten equal members) to 0.0014 in score, 0.00001 in NDCG.
Not covered: s and w_n are those of 124 (they move by < 0.01 for shifts between f5-aware families; the T15n weight is flat)."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/work/avito_ml_cup/runs/agents/research_1119"); sys.path.insert(0, "/work/avito_ml_cup/src")
import blendlib as bl
from avito.io import Split
from avito.metric import ndcg_per_feed
from avito.submit import rank_scores, write_submission

args = [a for a in sys.argv[1:] if not a.startswith("--")]; write = "--no-write" not in sys.argv
out_dir = Path(args[0]); spec = {}
for a in args[1:]:
    fam, rest = a.split("=", 1); share, members = rest.split(":", 1); spec[fam] = (float(share), members.split(","))
total_share = sum(s for s, _ in spec.values()); weights = {}
for fam, (share, members) in spec.items():
    for m in members: weights[m] = weights.get(m, 0.0) + share / total_share / len(members)
extra = [m for m in weights if not any(m in f for f in bl.FAMILIES.values())]
V = bl.SplitData("val", extra); y = np.load(f"{bl.R}/data/compact/val/cand_target.npy").astype(np.float64); n = V.n; even = np.arange(n) % 2 == 0
sv = V.final(weights); nd0 = ndcg_per_feed(V.off, y, V.final124); nd1 = ndcg_per_feed(V.off, y, sv); d = nd1 - nd0
dl = bl.log_rank(V, y, sv) - bl.log_rank(V, y, V.final124)
print(f"{out_dir.name}: val {nd1.mean():.5f} vs 124 {nd0.mean():.5f}: {d.mean():+.5f} ± {d.std() / np.sqrt(n):.5f} (even {d[even].mean():+.5f}, odd {d[~even].mean():+.5f}; log-rank t {dl.mean() / (dl.std() / np.sqrt(n) + 1e-12):+.2f}) | public contrast se {d.std() / np.sqrt(8578):.5f}")
noise = 0.0
for fam, (share, members) in spec.items():
    if len(members) > 1:
        noise += (share / total_share) ** 2 * float(np.stack([V.z[m] for m in members]).var(0, ddof=1).mean()) / len(members)
    else:
        noise += (share / total_share) ** 2 * 0.02
print(f"  seed-noise variance of the member average {noise:.5f} (124: 0.00166) -> expected NDCG effect of the noise change {-(noise - 0.00166) * 0.12:+.5f} (c 0.12)")
del V
T = bl.SplitData("test", extra); st = T.final(weights)
top0 = np.lexsort((-T.final124, T.feed))[T.off[:-1]]; top1 = np.lexsort((-st, T.feed))[T.off[:-1]]
lead = T.final124 > 50; print(f"  test: top-1 changed in {np.mean(top0 != top1) * 100:.1f} % of feeds; leak rows {int(lead.sum())}, still on top {bool((st[lead] > 50).all())}; within-feed corr with 124 {np.corrcoef(T.within_z(np.minimum(st, 20)), T.within_z(np.minimum(T.final124, 20)))[0, 1]:.4f}")
if write:
    out_dir.mkdir(parents=True, exist_ok=False)
    np.save(out_dir / "val_scores.npy", sv.astype(np.float32)); np.save(out_dir / "test_scores.npy", st.astype(np.float32))
    (out_dir / "run.json").write_text(json.dumps({"src": "runs/blend-124-123-halfpop", "tool": "runs/agents/research_1119/make_share_probe.py", "families": {f: {"share": s / total_share, "members": m} for f, (s, m) in spec.items()},
                                                  "val": float(nd1.mean()), "val_vs_124": float(d.mean()), "public_contrast_se": float(d.std() / np.sqrt(8578))}, indent=1) + "\n")
    test = Split(f"{bl.R}/data/compact/test")
    write_submission(np.repeat(np.asarray(test.feed_id), np.diff(T.off)), np.asarray(test.cand_item), rank_scores(T.off, st), out_dir / "submission.parquet", Path(f"{bl.R}/sample_submission.parquet"))
    print("  written", out_dir / "submission.parquet")
