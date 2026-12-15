"""07.12: COPY of runs/agents/research_1123/rebuild_finals_from_twins.py (md5 1798444f) with one addition: candidate
B2r = B2 built with the label nets' NEW test file (honestfit-plus-folds5-fvrate (1).parquet; original file cand_m096v_B2_wr58_w40_rfv5.parquet
from runs/agents/main/build_b2_rfv_1207.py).  CANDS entries may carry a 5th element = label-net test file; the val analog keeps the honest
plain-h4 val file for every candidate (the new file has no val part).  --write may also point inside runs/agents/main.

research_1123 (06.12): ONE tool from member predictions to the final candidate files, with a switch for the re-polished twins.

Why: the finals use the snapshot-averaged predictions of 36 polished members (nn-671..674, 701..718, 771..774, 901..910) and of 8
polished GitHub students whose weights were never saved.  After the re-polish run (jobs/s86_repolish_twins.sh -> nn-3NNN, and the
GitHub polish package -> <student>_pol) the finals have to be rebuilt from the twins' predictions and SUBMITTED, so that the
selected final is reproducible from saved weights.  This tool rebuilds the whole chain in memory:

    58 member predictions + blend 124 -> 161 / 214 / 215 / 226 (pipeline emulator) -> 227 (extrapolation lam 2) -> 237 (3 T terms)
    -> polish / T top-ups -> two-stage mix with the label-net file and the GitHub group -> block 096 inside (recipe S2) -> candidates

    # self-test: no twins -> must reproduce the four submitted / built files byte for byte (md5)
    flock runs/agents/heavy.lock nice -n 10 .venv/bin/python -I -B -u runs/agents/research_1123/rebuild_finals_from_twins.py --self-test
    # after the run (twin predictions pulled to runs/remote/nn-3NNN/{val,test}_scores_snap.npy, GitHub twins to DIR/<student>_pol_{val,test}.parquet)
    flock runs/agents/heavy.lock nice -n 10 .venv/bin/python -I -B -u runs/agents/research_1123/rebuild_finals_from_twins.py \
        --twins runs/remote --gh-twins runs/hz_hstale --gh-twins runs/hz_hpol_twins --write runs/agents/research_1123/repro_twins

Twin files looked up for nn-NNN: <twins>/nn-3NNN/<split>_scores_snap.npy, then <twins>/nn-3NNN-snap/<split>_scores.npy.
A missing twin stops the tool unless --allow-missing (then the original prediction is used and the member is listed).
Report: for every candidate, within-feed corr and first-place change against the ORIGINAL file (all scored feeds, first 30 % by time,
the rest) and the change of the val analog by day.  Nothing is sent; --write refuses to overwrite.
"""
import argparse
import hashlib
import os
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

T0 = time.time()
ROOT = "/work/avito_ml_cup"
sys.path.insert(0, f"{ROOT}/runs/agents/research_1119"); sys.path.insert(0, f"{ROOT}/src"); sys.path.insert(0, f"{ROOT}/runs/agents/main/session_1128")
import blendlib as bl  # noqa: E402
from avito.metric import ndcg_per_feed  # noqa: E402
from avito.submit import rank_scores, write_submission  # noqa: E402
from readlib import R, te, va  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--twins", default="", help="directory with the pulled twin runs nn-3NNN (e.g. runs/remote)")
ap.add_argument("--twin-prefix", default="3")
ap.add_argument("--gh-twins", action="append", default=[], help="directory with <student>_pol_{val,test}.parquet of re-polished GitHub students (repeatable)")
ap.add_argument("--allow-missing", action="store_true")
ap.add_argument("--write", default="", help="directory for the rebuilt candidate files (inside runs/agents/research_1123)")
ap.add_argument("--self-test", action="store_true", help="no twins: write each candidate to a scratch file, compare its md5 with the original, delete it")
A = ap.parse_args()
log = lambda m: print(f"[{time.time() - T0:5.0f} s] {m}", flush=True)  # noqa: E731
nn = lambda a, b: [f"nn-{i}" for i in range(a, b + 1)]  # noqa: E731
md5 = lambda p: hashlib.md5(Path(p).read_bytes()).hexdigest()[:8]  # noqa: E731
M = f"{R}/team_mix"
POLISHED = nn(671, 674) + nn(701, 718) + nn(771, 774) + nn(901, 910)
FAM = {"161": {"HEADS": (0.2, ["nn-292", "nn-294"]), "F5N": (0.4, nn(451, 454)), "S31": (0.4, nn(331, 334))},
       "214": {"HEADS": (0.2, ["nn-701", "nn-702"]), "S31": (0.4, nn(703, 706)), "F5R": (0.2, ["nn-707", "nn-708"]), "F5N": (0.2, nn(709, 714))},
       "215": {"HEADS": (0.2, ["nn-701", "nn-702"]), "F5N": (0.4, nn(715, 718)), "S31": (0.4, nn(703, 706))},
       "226": {"HEADS": (0.2, ["nn-701", "nn-702"]), "F5N": (0.4, nn(715, 718)), "S31": (0.4, nn(703, 706) + nn(671, 674))}}
INV = {"nn-701": "nn-292", "nn-702": "nn-294", "nn-703": "nn-331", "nn-704": "nn-332", "nn-705": "nn-333", "nn-706": "nn-334",
       "nn-715": "nn-451", "nn-716": "nn-452", "nn-717": "nn-453", "nn-718": "nn-454", "nn-671": "nn-411", "nn-672": "nn-412", "nn-673": "nn-413", "nn-674": "nn-414"}
TERMS = [(["nn-901", "nn-902"], ["nn-701", "nn-702"], 0.0792),
         (nn(903, 906) + nn(771, 774), nn(703, 706) + nn(671, 674), 0.1584),
         (nn(907, 910), nn(715, 718), 0.1584)]
EXTRA = sorted(set(sum([m for f in FAM.values() for _, m in f.values()], []) + nn(411, 414) + nn(771, 774) + nn(901, 910)) - set(sum(bl.FAMILIES.values(), [])))
KIND = {"hz_s961": "full", "hz_s962": "full", "hz_s961f": "full_f5", "hz_s962f": "full_f5", "hz_p961": "light", "hz_p962": "light", "hz_p961f": "light_f5", "hz_p962f": "light_f5"}
STEM = {"hz_s961": "hz_stage1", "hz_s962": "hz_h3", "hz_s961f": "hz_stage1", "hz_s962f": "hz_h3", "hz_p961": "hz_stage1b", "hz_p962": "hz_h4", "hz_p961f": "hz_stage1b", "hz_p962f": "hz_h4"}
# name -> (original file, label-net share, block 096 weight, GitHub polish dose)
LAB_OLD, LAB_NEW = "honestfit-plus-folds.parquet", "honestfit-plus-folds5-fvrate (1).parquet"
CANDS = {"B2": ("cand_m096v_B2_wr58_w40.parquet", 0.58, 0.40, 2.6), "B2h": ("cand_m096_S2h_w40_hz433.parquet", 0.58, 0.40, 2.6 / 0.6),
         "w45": ("cand_m096_S2_w45.parquet", 0.58, 0.45, 2.6), "w50": ("cand_m096_S2_w50.parquet", 0.58, 0.50, 2.6),
         "B2r": ("cand_m096v_B2_wr58_w40_rfv5.parquet", 0.58, 0.40, 2.6, LAB_NEW)}
MISSING = []


def member_file(m, split, twins):
    if twins and m in POLISHED:
        t = f"nn-{A.twin_prefix}{m[3:]}"
        for p in (f"{twins}/{t}/{split}_scores_snap.npy", f"{twins}/{t}-snap/{split}_scores.npy"):
            if os.path.exists(p):
                return p
        MISSING.append(f"{t} ({split})")
    return f"{ROOT}/runs/remote/{m}-snap/{split}_scores.npy"


def weights(fam):
    tot = sum(s for s, _ in fam.values()); w = {}
    for share, members in fam.values():
        for m in members:
            w[m] = w.get(m, 0.0) + share / tot / len(members)
    return w


def chain(split, twins):
    S = bl.SplitData(split, EXTRA); raw = {}
    for m in list(S.z):
        raw[m] = member_file(m, split, twins)
        if raw[m] != f"{ROOT}/runs/remote/{m}-snap/{split}_scores.npy":
            S.z[m] = S.feed_z(np.load(raw[m])).astype(np.float32)
    f32 = lambda x: x.astype(np.float32).astype(np.float64)  # noqa: E731  (every link is stored as float32 and re-read)
    out = {"124": S.final124}
    for k in ("161", "214", "215", "226"):
        out[k] = f32(S.final(weights(FAM[k])))
    w1 = weights(FAM["226"]); w0 = dict(w1)
    for p_, o_ in INV.items():
        w0[o_] = w0.get(o_, 0.0) + w0.pop(p_)
    out["227"] = f32(out["226"] + 1.0 * (S.within_z(S.group(w1)) - S.within_z(S.group(w0))))
    fz = S.feed_z; ld = lambda m: np.load(raw[m]).astype(np.float64)  # noqa: E731
    add = np.zeros(len(S.feed))
    for a, b, lam in TERMS:
        add += lam * (fz(np.mean([fz(ld(m)) for m in a], 0)) - fz(np.mean([fz(ld(m)) for m in b], 0)))
    out["237"] = f32(out["227"] + add)
    pools = {"pol": [np.load(raw[m]) for m in nn(671, 674)], "base": [np.load(raw[m]) for m in nn(411, 414)]}
    return out, pools


def gh_file(m, split, twin_dirs):
    for d in twin_dirs:
        p = f"{d}/{m}_pol_{split}.parquet"
        if os.path.exists(p):
            return p
    if twin_dirs:
        MISSING.append(f"{m}_pol ({split})")
    return f"{R}/hz_hpol/{m}_pol_{split}.parquet"


def gh_term(sp, split, twin_dirs, f5_weight=3.0):
    """returns hz -> z-scored GitHub group at polish dose hz.  Without GitHub twins the TEST path reads exactly what the production
    builders read (the stored group files hz31_test / hz31pol8_L10_test / hz31pol8_L26_test), so the files come out byte-identical."""
    HP = f"{ROOT}/runs/agents/research_1123/hzpol/out"

    def grp(zz):
        kind = {k: np.mean([zz[m] for m in zz if KIND[m] == k], 0) for k in ("full", "full_f5", "light", "light_f5")}
        return sp.z((f5_weight * (2 * kind["full_f5"] + kind["light_f5"]) / 3 + (2 * kind["full"] + kind["light"]) / 3) / (f5_weight + 1))
    G0 = sp.pq(f"{ROOT}/runs/merge_hz/hz31_{split}.parquet")
    if split == "test" and not twin_dirs:
        G1 = sp.pq(f"{HP}/hz31pol8_L10_test.parquet"); L26 = sp.pq(f"{HP}/hz31pol8_L26_test.parquet")
        return lambda hz: L26 if abs(hz - 2.6) < 1e-12 else sp.z(G0 + hz * (G1 - G0))
    G1 = grp({m: sp.pq(gh_file(m, split, twin_dirs)) for m in KIND})
    return lambda hz: sp.z(G0 + hz * (G1 - G0))


def finals(sp, out, pools, lab, GH, P):
    rows = sp.scored[sp.feed]; rms = lambda x: float(np.sqrt(np.mean(x[rows] ** 2)))  # noqa: E731
    z = sp.z
    ours = z(out["237"]); D161 = z(out["215"]) - z(out["161"]); size = rms(D161); unit = lambda x: x * size / rms(x)  # noqa: E731
    bench = lambda arrs: z(np.mean([z(a) for a in arrs], 0))  # noqa: E731
    polish = unit(D161 + unit(z(out["214"]) - z(out["124"])) + unit(bench(pools["pol"]) - bench(pools["base"])))
    Tt = ours - z(out["227"]); res = {}
    for nm, (_, wr, w, hz, *rf) in CANDS.items():
        r_ = lab[rf[0] if rf else LAB_OLD] if isinstance(lab, dict) else lab
        stage1 = ((1 - wr) * ours + wr * r_).astype(np.float32).astype(np.float64)
        base = z(0.7 * z(stage1) + 0.3 * GH(hz))
        res[nm] = z(z((1 - w) * base + w * P) + 1.5 * polish + 1.0 * Tt)
    return res


top = lambda sp, s: np.lexsort((-s, sp.feed))[sp.off[:-1]]  # noqa: E731
twins = "" if A.self_test else A.twins
gh_dirs = [] if A.self_test else A.gh_twins
if A.write:
    assert any(s in str(Path(A.write).resolve()) for s in ("runs/agents/research_1123", "runs/agents/main")), "--write must stay inside runs/agents/{research_1123,main}"

# ---------------------------------------------------------------- test
out_t, pools_t = chain("test", twins)
GHt = gh_term(te, "test", gh_dirs)
if MISSING and not A.allow_missing:
    sys.exit("STOP, twins missing (use --allow-missing to fall back to the originals): " + ", ".join(sorted(set(MISSING))))
lab_t = {f: te.pq(f"{M}/{f}") for f in {LAB_OLD} | {c[4] for c in CANDS.values() if len(c) > 4}}; Pt = te.pq(f"{M}/submission_096.parquet")
new_t = finals(te, out_t, pools_t, lab_t, GHt, Pt)
stamp = np.load(f"{ROOT}/data/compact/test/timestamp.npy").astype(np.int64); cut = np.quantile(stamp[te.scored], 0.30)
PUB, PRI = te.scored & (stamp <= cut), te.scored & (stamp > cut)
feed_id = (te.key >> 32).astype(np.int32); item_id = (te.key & 0xFFFFFFFF).astype(np.int32)
print(f"twins: {'none (production predictions)' if not twins else twins}; GitHub twins: {gh_dirs or 'none'}; fallbacks to originals: {sorted(set(MISSING)) or 'none'}")
print(f"\n=== TEST: rebuilt candidates against the ORIGINAL files")
for nm, (fname, *_) in CANDS.items():
    ref = te.pq(f"{M}/{fname}"); c = new_t[nm]; a, b = top(te, c), top(te, ref)
    same = bool(np.array_equal(rank_scores(te.off, c), rank_scores(te.off, ref)))
    line = (f"  {nm:4s} {fname:36s} corr {te.corr(c, ref):.6f}; first place differs in {np.mean((a != b)[te.scored]) * 100:.2f} % of scored feeds "
            f"(first 30 % by time {np.mean((a != b)[PUB]) * 100:.2f} %, the rest {np.mean((a != b)[PRI]) * 100:.2f} %); same order {same}")
    if A.self_test or A.write:
        odir = Path(A.write or f"{ROOT}/runs/agents/main/repro_twins_1207/selftest"); odir.mkdir(parents=True, exist_ok=True)
        dst = odir / (fname.replace(".parquet", "_selftest.parquet" if A.self_test else "_twin.parquet"))
        if dst.exists() and not A.self_test:
            sys.exit(f"refusing: {dst} exists")
        write_submission(feed_id, item_id, c.astype(np.float32) + rank_scores(te.off, c) * np.float32(1e-5), dst, Path(f"{ROOT}/sample_submission.parquet"))
        line += f" | written md5 {md5(dst)} (original {md5(f'{M}/{fname}')})"
        if A.self_test:
            line += " SELF-TEST " + ("PASS" if md5(dst) == md5(f"{M}/{fname}") else "FAIL"); dst.unlink()
        else:
            line += f" -> {dst}"
    print(line, flush=True)
del out_t, pools_t, new_t
log("test done")
if A.self_test:
    sys.exit(0)

# ---------------------------------------------------------------- val analog (honest files), twins vs production
y = va.y; feed = va.feed; n = va.n
stamp_v = np.load(f"{ROOT}/data/compact/val/timestamp.npy").astype(np.int64); day = (stamp_v + 3 * 3600) // 86400; d0 = day[va.scored].min()
lab_v = va.pq(f"{M}/honest-plain-h4-val.parquet")
t = pl.read_parquet(f"{M}/block096_val.parquet")
k_ = (t["feed_id"].to_numpy().astype(np.int64) << 32) | t["item_id"].to_numpy().astype(np.int64)
a_, b_ = np.argsort(va.key, kind="stable"), np.argsort(k_, kind="stable")
pos = np.searchsorted(va.key[a_], k_[b_]); assert np.array_equal(va.key[a_][pos], k_[b_])
rawp = np.full(len(y), np.nan); rawp[a_[pos]] = t["score"].to_numpy().astype(np.float64)[b_]
have_f = np.bincount(feed, np.isfinite(rawp), n) == va.sizes
OK = va.scored & have_f; TUo, THo = OK & (day <= d0 + 1), OK & (day >= d0 + 2)
Pv = va.z(np.where(np.isfinite(rawp), rawp, 0.0))
nd = lambda s: ndcg_per_feed(va.off, y, s)  # noqa: E731
n_missing = len(MISSING)
out_p, pools_p = chain("val", ""); GHp = gh_term(va, "val", [])
prod_v = finals(va, out_p, pools_p, lab_v, GHp, Pv); del out_p, pools_p
out_w, pools_w = chain("val", twins); GHw = gh_term(va, "val", gh_dirs)
twin_v = finals(va, out_w, pools_w, lab_v, GHw, Pv)
if len(MISSING) > n_missing and not A.allow_missing:
    sys.exit("STOP, val twins missing: " + ", ".join(sorted(set(MISSING[n_missing:]))))
print(f"\n=== VAL analog ({int(OK.sum())} scored feeds): rebuilt with twins minus production (mean of the two days ± se)")
for nm in CANDS:
    d = nd(twin_v[nm]) - nd(prod_v[nm]); se = np.sqrt((d[TUo].var(ddof=1) / TUo.sum() + d[THo].var(ddof=1) / THo.sum()) / 4)
    print(f"  {nm:4s} production {nd(prod_v[nm])[OK].mean():.5f}: {(d[TUo].mean() + d[THo].mean()) / 2:+.5f} ± {se:.5f} (Tue {d[TUo].mean():+.5f}, Thu {d[THo].mean():+.5f}); "
          f"corr {va.corr(twin_v[nm], prod_v[nm]):.6f}; first place differs in {np.mean((top(va, twin_v[nm]) != top(va, prod_v[nm]))[OK]) * 100:.2f} %", flush=True)
log("DONE")
