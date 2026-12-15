"""research_1123: extrapolated production polish.  For a base blend of the 124 pipeline (124 itself, or a blend built by make_share_probe.py /
make_blend_v2.py whose run.json lists its families), take every member that has a polished version (s58 mapping below, local snapshots),
and move the blend LAM displacements along  D_g = within_z(NN group with polished members) - within_z(NN group with the originals):

    new score = BASE + LAM * D_g          (LAM = 1 is exactly the plain member swap)

A base that is ALREADY built from polished members (blends 214-222 of the main line, bench members 671-674 included) is detected by its
run.json: the originals are put back to get D_g and the result is BASE + (LAM - 1) * D_g, so LAM keeps its meaning (total displacement).

Rule for LAM (REPORT.md, finding 1): the val / ruler optimum sits at a total displacement rms of 0.08-0.10 z, i.e. LAM ~ 0.09 / rms(D_g):
about 2 when every member of the blend is polished (rms 0.045), 2.5 when 80 % of the group is (rms 0.036).  Default 2.0.

    .venv/bin/python -I runs/agents/research_1123/make_prod_extrapolated.py OUT_DIR --lam 2.0 [--base runs/blend-124-123-halfpop] [--no-write]

Prints the val read against the base (scored-like = named users' last feeds; Tue / Thu; log-rank t) and writes OUT_DIR/{val_scores.npy,
test_scores.npy, run.json, submission.parquet}."""
import json
import os
import sys
from pathlib import Path
import numpy as np

R = "/work/avito_ml_cup"; sys.path.insert(0, f"{R}/runs/agents/research_1119"); sys.path.insert(0, f"{R}/src")
import blendlib as bl
from avito.io import Split
from avito.metric import ndcg_per_feed
from avito.submit import rank_scores, write_submission

MAP = {"nn-292": "nn-701", "nn-294": "nn-702", "nn-331": "nn-703", "nn-332": "nn-704", "nn-333": "nn-705", "nn-334": "nn-706", "nn-311": "nn-707", "nn-313": "nn-708", "nn-312": "nn-709", "nn-314": "nn-710",
       "nn-401": "nn-711", "nn-402": "nn-712", "nn-403": "nn-713", "nn-404": "nn-714", "nn-451": "nn-715", "nn-452": "nn-716", "nn-453": "nn-717", "nn-454": "nn-718"}
argv = sys.argv[1:]; write = "--no-write" not in argv
opt = lambda name, default: argv[argv.index(name) + 1] if name in argv else default
out_dir = Path([a for i, a in enumerate(argv) if not a.startswith("--") and not (i > 0 and argv[i - 1] in ("--lam", "--base"))][0])
lam = float(opt("--lam", "2.0")); base_dir = Path(opt("--base", f"{R}/runs/blend-124-123-halfpop"))
rj = json.load(open(base_dir / "run.json")) if (base_dir / "run.json").exists() else {}
if "families" in rj:
    w0 = {}
    for fam in rj["families"].values():
        for m in fam["members"]:
            w0[m] = w0.get(m, 0.0) + fam["share"] / len(fam["members"])
else:
    w0 = dict(bl.weights_124())
INV = {p_: o_ for o_, p_ in MAP.items()}; INV.update({"nn-671": "nn-411", "nn-672": "nn-412", "nn-673": "nn-413", "nn-674": "nn-414"})   # bench polished -> originals
already = {m: INV[m] for m in w0 if m in INV}          # the base is (partly) built from polished members already (blends 214-222)
if already:
    # base = polished blend: displacement = group(base members) - group(with the originals back); new = base + (lam - 1) * D_g
    w1 = dict(w0); w0 = dict(w1)
    for p_, o_ in already.items():
        w0[o_] = w0.get(o_, 0.0) + w0.pop(p_)
    have = {o_: p_ for p_, o_ in already.items()}; lam_add = lam - 1.0
else:
    have = {o: p for o, p in MAP.items() if o in w0 and os.path.exists(f"{R}/runs/remote/{p}-snap/val_scores.npy") and os.path.exists(f"{R}/runs/remote/{p}-snap/test_scores.npy")}
    w1 = dict(w0)
    for o_, p_ in have.items():
        w1[p_] = w1.pop(o_)
    lam_add = lam
extra = tuple(sorted((set(w0) | set(w1)) - set(sum(bl.FAMILIES.values(), []))))
res = {}
for split in ("val", "test"):
    S = bl.SplitData(split, extra)
    D = S.within_z(S.group(w1)) - S.within_z(S.group(w0))
    base = np.load(base_dir / f"{split}_scores.npy").astype(np.float64)
    res[split] = (base + lam_add * D, base, D, S.off, S.feed, S.n, S.ts)
    del S
new, base, D, off, feed, n, ts = res["val"]
y = np.load(f"{R}/data/compact/val/cand_target.npy").astype(np.float64); uid = np.load(f"{R}/data/compact/val/user_id.npy").astype(np.int64)
o = np.lexsort((ts, uid)); u = uid[o]; last = np.zeros(n, bool); last[o] = np.r_[u[1:] != u[:-1], True]; scored = (uid != 0) & last
day = (ts + 3 * 3600) // 86400; day -= day.min(); tue = day <= 1
def lrank(s):
    order = np.lexsort((-s, feed)); rank = np.empty(len(s)); rank[order] = np.arange(len(s)) - off[:-1][feed[order]]
    return np.bincount(feed, y * -np.log1p(rank), n) / np.maximum(np.bincount(feed, y, n), 1)
d = ndcg_per_feed(off, y, new) - ndcg_per_feed(off, y, base); dl = lrank(new) - lrank(base); m = scored; v_new = float(ndcg_per_feed(off, y, new).mean())
share = sum(w0[o_] for o_ in have) / sum(w0.values())
print(f"{out_dir.name}: base {base_dir.name} + {lam_add:g} * D_g (total lam {lam:g}{', base already polished' if already else ''}); polished members used {len(have)} of {len(w0)} (share {share:.2f}): {' '.join(sorted(have.values()))}; rms of D_g val {np.sqrt(np.mean(D ** 2)):.4f} / test {np.sqrt(np.mean(res['test'][2] ** 2)):.4f}")
print(f"  val vs base, scored-like feeds: {d[m].mean():+.5f} ± {d[m].std() / np.sqrt(m.sum()):.5f} (log-rank t {dl[m].mean() / (dl[m].std() / np.sqrt(m.sum())):+.1f}; Tue {d[m & tue].mean():+.5f}, Thu {d[m & ~tue].mean():+.5f})"
      f" | all feeds {d.mean():+.5f} ± {d.std() / np.sqrt(n):.5f} | val {v_new:.5f} | public contrast se {d[m].std() / np.sqrt(8170):.5f}")
tn, tb, toff, tfeed = res["test"][0], res["test"][1], res["test"][3], res["test"][4]
top0 = np.lexsort((-tb, tfeed))[toff[:-1]]; top1 = np.lexsort((-tn, tfeed))[toff[:-1]]
print(f"  test: top-1 changed in {np.mean(top0 != top1) * 100:.1f} % of feeds; leak rows {(tb > 50).sum()}, still on top {bool((tn[tb > 50] > 50).all())}")
if write:
    out_dir.mkdir(parents=True, exist_ok=False)
    np.save(out_dir / "val_scores.npy", new.astype(np.float32)); np.save(out_dir / "test_scores.npy", tn.astype(np.float32))
    (out_dir / "run.json").write_text(json.dumps({"src": str(base_dir), "tool": "runs/agents/research_1123/make_prod_extrapolated.py", "lam": lam, "lam_added_to_base": lam_add, "base_already_polished": bool(already), "polished_members": have, "polished_share": share,
                                                  "val": v_new, "val_vs_base_scored": float(d[m].mean()), "val_vs_base_se": float(d[m].std() / np.sqrt(m.sum())), "val_tue": float(d[m & tue].mean()),
                                                  "val_thu": float(d[m & ~tue].mean()), "public_contrast_se": float(d[m].std() / np.sqrt(8170))}, indent=1) + "\n")
    test = Split(f"{R}/data/compact/test")
    write_submission(np.repeat(np.asarray(test.feed_id), np.diff(toff)), np.asarray(test.cand_item), rank_scores(toff, tn), out_dir / "submission.parquet", Path(f"{R}/sample_submission.parquet"))
    print("  written", out_dir / "submission.parquet")
