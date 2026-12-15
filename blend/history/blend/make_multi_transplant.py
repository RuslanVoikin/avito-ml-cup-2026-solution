"""research_1123 tool: add SEVERAL bench directions to a finished blend.   new = BASE + sum_i lam_i * [fz(mean fz(A_i)) - fz(mean fz(B_i))]

    .venv/bin/python -I runs/agents/research_1123/make_multi_transplant.py BASE_DIR OUT_DIR "A1,A2,..:B1,B2,..:lam" ["...:lam" ...] [--no-write] [--val-half odd]

BASE_DIR = any folder with val_scores.npy and test_scores.npy (a blend of the main line or a candidate of this folder).
Member scores: runs/remote/<m>-snap/{val,test}_scores.npy, runs/remote/<m>/{val,test}_scores_snap.npy or runs/remote/<m>/{val,test}_scores.npy;
"nn-703@snaplong" / "nn-703@snap" / "nn-703@final" pick one file kind of runs/remote/nn-703/ explicitly (trajectory directions, t2_trajectory_val.py).
Prints the val read against the base on scored-like feeds (named users' last feeds; Tue / Thu; log-rank t; --val-half odd: only the odd val
feeds, for arms that trained on the even half) and the public contrast se; writes val / test scores, run.json and submission.parquet."""
import json
import os
import sys
from pathlib import Path
import numpy as np
R = "/work/avito_ml_cup"; sys.path.insert(0, f"{R}/src")
from avito.io import Split
from avito.metric import ndcg_per_feed
from avito.submit import rank_scores, write_submission
argv = sys.argv[1:]; write = "--no-write" not in argv; half = argv[argv.index("--val-half") + 1] if "--val-half" in argv else ""
pos = [a for i, a in enumerate(argv) if not a.startswith("--") and not (i > 0 and argv[i - 1] == "--val-half")]
base_dir, out_dir = Path(pos[0]), Path(pos[1]); TERMS = []
for sp in pos[2:]:
    a, b, lam = sp.split(":"); TERMS.append((a.split(","), b.split(","), float(lam)))
def load(m, split):
    if "@" in m:                                    # nn-703@snaplong -> runs/remote/nn-703/<split>_scores_snaplong.npy ; nn-703@final -> runs/remote/nn-703/<split>_scores.npy
        name, kind = m.split("@"); q = f"{R}/runs/remote/{name}/{split}_scores{'' if kind == 'final' else '_' + kind}.npy"
        if not os.path.exists(q):
            raise SystemExit(f"{m}: {q} missing")
        return np.load(q).astype(np.float64)
    for p in (f"{R}/runs/remote/{m}-snap/{split}_scores.npy", f"{R}/runs/remote/{m}/{split}_scores_snap.npy", f"{R}/runs/remote/{m}/{split}_scores.npy"):
        if os.path.exists(p):
            return np.load(p).astype(np.float64)
    raise SystemExit(f"{m}: no {split} scores in runs/remote")
res = {}
for split in ("val", "test"):
    off = np.load(f"{R}/data/compact/{split}/cand_off.npy").astype(np.int64); sizes = np.diff(off); n = len(sizes); feed = np.repeat(np.arange(n), sizes)
    def fz(s):
        c = s - (np.bincount(feed, s, n) / sizes)[feed]; return c / (np.sqrt(np.bincount(feed, c * c, n) / np.maximum(sizes - 1, 1))[feed] + 1e-9)
    base = np.load(base_dir / f"{split}_scores.npy").astype(np.float64); add = np.zeros(len(base)); info = []
    for a, b, lam in TERMS:
        d = fz(np.mean([fz(load(m, split)) for m in a], 0)) - fz(np.mean([fz(load(m, split)) for m in b], 0)); add += lam * d; info.append(float(np.sqrt(np.mean(d ** 2))))
    res[split] = (base + add, base, off, feed, n, info, float(np.sqrt(np.mean(add ** 2))))
new, base, off, feed, n, info, tot = res["val"]
y = np.load(f"{R}/data/compact/val/cand_target.npy").astype(np.float64); uid = np.load(f"{R}/data/compact/val/user_id.npy").astype(np.int64); ts = np.load(f"{R}/data/compact/val/timestamp.npy").astype(np.int64)
o = np.lexsort((ts, uid)); u = uid[o]; last = np.zeros(n, bool); last[o] = np.r_[u[1:] != u[:-1], True]; m = (uid != 0) & last
if half == "odd":
    m &= np.arange(n) % 2 == 1
day = (ts + 3 * 3600) // 86400; day -= day.min(); tue = day <= 1
def lrank(s):
    order = np.lexsort((-s, feed)); rank = np.empty(len(s)); rank[order] = np.arange(len(s)) - off[:-1][feed[order]]
    return np.bincount(feed, y * -np.log1p(rank), n) / np.maximum(np.bincount(feed, y, n), 1)
d = ndcg_per_feed(off, y, new) - ndcg_per_feed(off, y, base); dl = lrank(new) - lrank(base)
print(f"{out_dir.name}: base {base_dir.name} + " + " + ".join(f"{lam:g} * ({'+'.join(a)} - {'+'.join(b)}) [rms {r:.4f}]" for (a, b, lam), r in zip(TERMS, info)) + f"; total added rms {tot:.4f} z (test {res['test'][6]:.4f})")
print(f"  val vs base, scored-like feeds{' (ODD half only)' if half == 'odd' else ''} ({int(m.sum())}): {d[m].mean():+.5f} ± {d[m].std() / np.sqrt(m.sum()):.5f} (log-rank t {dl[m].mean() / (dl[m].std() / np.sqrt(m.sum())):+.1f};"
      f" Tue {d[m & tue].mean():+.5f}, Thu {d[m & ~tue].mean():+.5f}) | val {float(ndcg_per_feed(off, y, new).mean()):.5f} | public contrast se {d[m].std() / np.sqrt(8170):.5f}")
tn, tb, toff, tfeed = res["test"][0], res["test"][1], res["test"][2], res["test"][3]
top0 = np.lexsort((-tb, tfeed))[toff[:-1]]; top1 = np.lexsort((-tn, tfeed))[toff[:-1]]
print(f"  test: top-1 changed in {np.mean(top0 != top1) * 100:.1f} % of feeds; leak rows {(tb > 50).sum()}, still on top {bool((tn[tb > 50] > 50).all())}")
if write:
    out_dir.mkdir(parents=True, exist_ok=False)
    np.save(out_dir / "val_scores.npy", new.astype(np.float32)); np.save(out_dir / "test_scores.npy", tn.astype(np.float32))
    (out_dir / "run.json").write_text(json.dumps({"src": str(base_dir), "tool": "runs/agents/research_1123/make_multi_transplant.py", "terms": [{"a": a, "b": b, "lam": lam} for a, b, lam in TERMS],
                                                  "val": float(ndcg_per_feed(off, y, new).mean()), "val_vs_base_scored": float(d[m].mean()), "val_vs_base_se": float(d[m].std() / np.sqrt(m.sum())),
                                                  "val_tue": float(d[m & tue].mean()), "val_thu": float(d[m & ~tue].mean()), "public_contrast_se": float(d[m].std() / np.sqrt(8170))}, indent=1) + "\n")
    test = Split(f"{R}/data/compact/test")
    write_submission(np.repeat(np.asarray(test.feed_id), np.diff(toff)), np.asarray(test.cand_item), rank_scores(toff, tn), out_dir / "submission.parquet", Path(f"{R}/sample_submission.parquet"))
    print("  written", out_dir / "submission.parquet")
