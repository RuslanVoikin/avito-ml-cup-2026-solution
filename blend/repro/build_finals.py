"""Level 1, step 10: predictions of the models -> the two final submission files (B2 and B2h).

Notation: z(x) = z-score inside the feed (population std); fz(x) = the same with the sample std (as scripts/blend_fixed.py).

1. Family of distilled networks ("ours").  A family blend with member weights w is
       final(w) = z( fz( sum_j w_j fz(member_j) + [history < 20 events] * 0.2 * mean fz(LightGBM members) ) ) + REST,
   REST = blend 124 - z(group of the 124 members): the additive post terms of blend 124 (repro/level1_finals.sh, steps 2-8).
       161 / 214 / 215 / 226 = final(w) for four member sets (FAM below; shares of the families HEADS / F5N / S31 / F5R)
       227 = 226 + 1.0 * ( z(group(226 members)) - z(group(the same slots with the un-polished members)) )    polish, extrapolated (lambda 2)
       237 = 227 + sum_k lam_k * ( fz(mean of the T-mask polished members) - fz(mean of the plain polished members) )   (TERMS below)
   Every link is rounded to float32, as the stored files were.
2. Group of the open solution:  GH(d) = z( G0 + d * (G1 - G0) ),  G0 = group of the 8 base students (repro/build_github_group.py),
   G1 = the same group formula over the 8 polished students;  d = 2.6 (B2) or 2.6 / 0.6 (B2h).
3. Top-ups (both from our family), unit(x) = x scaled to the root mean square of D161 over the scored feeds:
       D161   = z(215) - z(161)
       polish = unit( D161 + unit(z(214) - z(124)) + unit(bench(nn-671..674) - bench(nn-411..414)) ),   bench(a) = z(mean z(a_i))
       T      = z(237) - z(227)
4. The mix (wr = 0.58, w = 0.40):
       stage1 = float32( (1 - wr) * z(237) + wr * z(label-trained networks' file) )
       base   = z( 0.7 * z(stage1) + 0.3 * GH(d) )
       final  = z( z( (1 - w) * base + w * z(block 096 file) ) + 1.5 * polish + 1.0 * T )
5. File: score = float32(final) + 1e-5 * rank inside the feed (no ties), written with avito.submit.write_submission.

The 36 polished members nn-671..674, 701..718, 771..774, 901..910 are read from their re-runs with saved snapshot weights,
nn-3671 .. nn-3910 ("twins": the same start state, seed, teacher, inputs; job jobs/s86_repolish_twins.sh):
    <twins>/nn-3NNN/test_scores_snap.npy     snapshot average written by the training run (the submitted files use these), or
    <twins>/nn-3NNN-snap/test_scores.npy     the same re-scored from the saved weights (scripts/rescore_nn.py --snap-states 6).

    python -I repro/build_finals.py --blend124 repro_out/level1/blend-124 --github-base repro_out/level1/github_group/hz31_test.parquet \
        --out repro_out/level1/finals
"""
import argparse
import hashlib
import os
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(os.environ.get("AVITO_ROOT") or Path(__file__).resolve().parents[1])
sys.path.insert(0, str(ROOT / "src"))
from avito.submit import rank_scores, write_submission  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--members", default="runs/remote", help="predictions of the networks and LightGBM members: <member>-snap/test_scores.npy, <gbdt>/test_scores.npy")
ap.add_argument("--twins", default="runs/remote", help="predictions of the 36 polished networks nn-3NNN (see the docstring)")
ap.add_argument("--blend124", default="repro_out/level1/blend-124", help="directory with test_scores.npy of blend 124")
ap.add_argument("--github-base", default="repro_out/level1/github_group/hz31_test.parquet")
ap.add_argument("--github-polished", action="append", default=None,
                help="directory with <student>_pol_test.parquet of the polished students (repeatable; default runs/hz_hstale and runs/hz_hlight)")
ap.add_argument("--labels-nets", default="team_inputs/honestfit-plus-folds.parquet", help="file of the block of label-trained networks")
ap.add_argument("--block096", default="team_inputs/submission_096.parquet", help="file of block 096")
ap.add_argument("--sample", default="sample_submission.parquet")
ap.add_argument("--out", default="repro_out/level1/finals")
ap.add_argument("--only", default="", choices=["", "B2", "B2h"], help="build one of the two files")
ap.add_argument("--wr-out", default="", help="also write the mix of B2 without block 096 (w = 0): an input of repro/late_final.sh")
A = ap.parse_args()
T0 = time.time()
rel = lambda p: p if os.path.isabs(str(p)) else str(ROOT / p)  # noqa: E731
log = lambda m: print(f"[{time.time() - T0:5.0f} s] {m}", flush=True)  # noqa: E731
nn = lambda a, b: [f"nn-{i}" for i in range(a, b + 1)]  # noqa: E731
MEMBERS, TWINS = rel(A.members), rel(A.twins)
GH_DIRS = [rel(d) for d in (A.github_polished or ["runs/hz_hstale", "runs/hz_hlight"])]

# ---------------------------------------------------------------- composition
FAMILIES_124 = {"HEADS": ["nn-292", "nn-294"], "F5R": ["nn-311", "nn-313"],
                "F5N": ["nn-312", "nn-314", "nn-401", "nn-402", "nn-403", "nn-404"], "S31": ["nn-331", "nn-332", "nn-333", "nn-334"]}
SHARES_124 = {"HEADS": 0.2, "F5R": 0.2, "F5N": 0.2, "S31": 0.4}
GBDT = ["lgb-c0123-c1n", "r1-c0-c1leak0", "r1-c0-c1"]
POLISHED = nn(671, 674) + nn(701, 718) + nn(771, 774) + nn(901, 910)
FAM = {"161": {"HEADS": (0.2, ["nn-292", "nn-294"]), "F5N": (0.4, nn(451, 454)), "S31": (0.4, nn(331, 334))},
       "214": {"HEADS": (0.2, ["nn-701", "nn-702"]), "S31": (0.4, nn(703, 706)), "F5R": (0.2, ["nn-707", "nn-708"]), "F5N": (0.2, nn(709, 714))},
       "215": {"HEADS": (0.2, ["nn-701", "nn-702"]), "F5N": (0.4, nn(715, 718)), "S31": (0.4, nn(703, 706))},
       "226": {"HEADS": (0.2, ["nn-701", "nn-702"]), "F5N": (0.4, nn(715, 718)), "S31": (0.4, nn(703, 706) + nn(671, 674))}}
# polished member -> the member it was polished from
INV = {"nn-701": "nn-292", "nn-702": "nn-294", "nn-703": "nn-331", "nn-704": "nn-332", "nn-705": "nn-333", "nn-706": "nn-334",
       "nn-715": "nn-451", "nn-716": "nn-452", "nn-717": "nn-453", "nn-718": "nn-454", "nn-671": "nn-411", "nn-672": "nn-412", "nn-673": "nn-413", "nn-674": "nn-414"}
# (members polished with the test-faithful vector masks, their plain polished counterparts, weight)
TERMS = [(["nn-901", "nn-902"], ["nn-701", "nn-702"], 0.0792),
         (nn(903, 906) + nn(771, 774), nn(703, 706) + nn(671, 674), 0.1584),
         (nn(907, 910), nn(715, 718), 0.1584)]
EXTRA = sorted(set(sum([m for f in FAM.values() for _, m in f.values()], []) + nn(411, 414) + nn(771, 774) + nn(901, 910))
               - set(sum(FAMILIES_124.values(), [])))
# kind of each student of the open solution
KIND = {"hz_s961": "full", "hz_s962": "full", "hz_s961f": "full_f5", "hz_s962f": "full_f5", "hz_p961": "light", "hz_p962": "light", "hz_p961f": "light_f5", "hz_p962f": "light_f5"}
# name -> (file name, share of the label-trained networks wr, weight of block 096 w, polish dose of the open-solution group, md5 of the submitted file)
CANDS = {"B2": ("cand_m096v_B2_wr58_w40_twin.parquet", 0.58, 0.40, 2.6, "4e999113977ae454144ac946e5fcc620"),
         "B2h": ("cand_m096_S2h_w40_hz433_twin.parquet", 0.58, 0.40, 2.6 / 0.6, "9e0d1270b36104ffe332bac92fbf0d38")}
if A.only:
    CANDS = {A.only: CANDS[A.only]}
if A.wr_out:
    CANDS["WR"] = (os.path.abspath(rel(A.wr_out)), 0.58, 0.0, 2.6, "")


def member_file(m):
    if m in POLISHED:
        t = f"nn-3{m[3:]}"
        for p in (f"{TWINS}/{t}/test_scores_snap.npy", f"{TWINS}/{t}-snap/test_scores.npy"):
            if os.path.exists(p):
                return p
        sys.exit(f"STOP: no predictions of {t} under {TWINS}")
    return f"{MEMBERS}/{m}-snap/test_scores.npy"


def weights(fam):
    tot = sum(s for s, _ in fam.values()); w = {}
    for share, members in fam.values():
        for m in members:
            w[m] = w.get(m, 0.0) + share / tot / len(members)
    return w


def weights_124():
    w = {}
    for fam, members in FAMILIES_124.items():
        for m in members:
            w[m] = w.get(m, 0.0) + SHARES_124[fam] / len(members)
    return w


class Test:
    """the test split: feed geometry, the scored feeds (the last feed of every named user), key-aligned parquet reading"""

    def __init__(self):
        base = ROOT / "data/compact/test"
        self.off = np.load(base / "cand_off.npy").astype(np.int64)
        self.sizes = np.diff(self.off); self.n = len(self.sizes); self.feed = np.repeat(np.arange(self.n), self.sizes)
        self.key = (np.repeat(np.load(base / "feed_id.npy").astype(np.int64), self.sizes) << 32) | np.load(base / "cand_item.npy").astype(np.int64)
        stamp, user = np.load(base / "timestamp.npy").astype(np.int64), np.load(base / "user_id.npy").astype(np.int64)
        order = np.lexsort((stamp, user)); last = np.zeros(len(user), bool)
        last[order] = np.r_[user[order][1:] != user[order][:-1], True]
        self.scored = (user != 0) & last
        self.hist_len = np.diff(np.load(base / "hist_off.npy"))

    def z(self, x):
        x = np.asarray(x, np.float64); c = x - (np.bincount(self.feed, x, self.n) / self.sizes)[self.feed]
        return c / (np.sqrt(np.bincount(self.feed, c * c, self.n) / self.sizes)[self.feed] + 1e-9)

    def pq(self, path):
        t = pl.read_parquet(path, columns=["feed_id", "item_id", "score"])
        k = (t["feed_id"].to_numpy().astype(np.int64) << 32) | t["item_id"].to_numpy().astype(np.int64)
        s = t["score"].to_numpy().astype(np.float64)
        if np.array_equal(k, self.key):
            return self.z(s)
        a, b = np.argsort(self.key, kind="stable"), np.argsort(k, kind="stable")
        assert np.array_equal(self.key[a], k[b]), path
        out = np.empty(len(s)); out[a] = s[b]
        return self.z(out)

    def feed_z(self, score):
        """z-score with the sample std (scripts/blend_fixed.py)"""
        s = np.asarray(score, np.float64)
        c = s - (np.bincount(self.feed, s, self.n) / self.sizes)[self.feed]
        sd = np.sqrt(np.bincount(self.feed, c * c, self.n) / np.maximum(self.sizes - 1, 1))
        return c / (sd[self.feed] + 1e-9)

    def within_z(self, x):
        """z-score with the population std (jobs/local/post16.py)"""
        x = np.nan_to_num(np.asarray(x, np.float64))
        c = x - (np.bincount(self.feed, x, self.n) / self.sizes)[self.feed]
        return c / (np.sqrt(np.bincount(self.feed, c * c, self.n) / self.sizes)[self.feed] + 1e-9)


te = Test()


class Family:
    """the family blend around blend 124: final(w) = within_z(group(w)) + REST"""

    def __init__(self):
        self.z = {}
        for fam in FAMILIES_124.values():
            for m in fam:
                self.z[m] = te.feed_z(np.load(f"{MEMBERS}/{m}-snap/test_scores.npy")).astype(np.float32)
        gb = np.mean([te.feed_z(np.load(f"{MEMBERS}/{g}/test_scores.npy")) for g in GBDT], axis=0)
        self.gb = (np.where(te.hist_len < 20, 0.2, 0.0)[te.feed] * gb).astype(np.float32)
        self.final124 = np.load(f"{rel(A.blend124)}/test_scores.npy").astype(np.float64)
        self.rest = self.final124 - te.within_z(self.group(weights_124()))
        self.raw = {}
        for m in EXTRA:
            self.raw[m] = member_file(m)
            self.z[m] = te.feed_z(np.load(self.raw[m])).astype(np.float32)

    def group(self, w):
        total = sum(w.values())
        s = np.zeros(len(te.feed))
        for m, wm in w.items():
            s += (wm / total) * self.z[m]
        return te.feed_z(s + self.gb)

    def final(self, w):
        return te.within_z(self.group(w)) + self.rest


def chain():
    S = Family()
    f32 = lambda x: x.astype(np.float32).astype(np.float64)  # noqa: E731  (every link was stored as float32 and re-read)
    out = {"124": S.final124}
    for k in ("161", "214", "215", "226"):
        out[k] = f32(S.final(weights(FAM[k])))
    w1 = weights(FAM["226"]); w0 = dict(w1)
    for p_, o_ in INV.items():
        if p_ in w0:
            w0[o_] = w0.get(o_, 0.0) + w0.pop(p_)
    out["227"] = f32(out["226"] + 1.0 * (te.within_z(S.group(w1)) - te.within_z(S.group(w0))))
    fz = te.feed_z; ld = lambda m: np.load(S.raw[m]).astype(np.float64)  # noqa: E731
    add = np.zeros(len(te.feed))
    for a, b, lam in TERMS:
        add += lam * (fz(np.mean([fz(ld(m)) for m in a], 0)) - fz(np.mean([fz(ld(m)) for m in b], 0)))
    out["237"] = f32(out["227"] + add)
    pools = {"pol": [np.load(S.raw[m]) for m in nn(671, 674)], "base": [np.load(S.raw[m]) for m in nn(411, 414)]}
    return out, pools


def gh_term(f5_weight=3.0):
    def gh_file(m):
        for d in GH_DIRS:
            p = f"{d}/{m}_pol_test.parquet"
            if os.path.exists(p):
                return p
        sys.exit(f"STOP: no predictions of the polished student {m} under {GH_DIRS}")

    def grp(zz):
        kind = {k: np.mean([zz[m] for m in zz if KIND[m] == k], 0) for k in ("full", "full_f5", "light", "light_f5")}
        return te.z((f5_weight * (2 * kind["full_f5"] + kind["light_f5"]) / 3 + (2 * kind["full"] + kind["light"]) / 3) / (f5_weight + 1))
    G0 = te.pq(rel(A.github_base))
    G1 = grp({m: te.pq(gh_file(m)) for m in KIND})
    return lambda hz: te.z(G0 + hz * (G1 - G0))


def finals(out, pools, lab, GH, P):
    rows = te.scored[te.feed]; rms = lambda x: float(np.sqrt(np.mean(x[rows] ** 2)))  # noqa: E731
    z = te.z
    ours = z(out["237"]); D161 = z(out["215"]) - z(out["161"]); size = rms(D161); unit = lambda x: x * size / rms(x)  # noqa: E731
    bench = lambda arrs: z(np.mean([z(a) for a in arrs], 0))  # noqa: E731
    polish = unit(D161 + unit(z(out["214"]) - z(out["124"])) + unit(bench(pools["pol"]) - bench(pools["base"])))
    Tt = ours - z(out["227"]); res = {}
    for nm, (_, wr, w, hz, _) in CANDS.items():
        stage1 = ((1 - wr) * ours + wr * lab).astype(np.float32).astype(np.float64)
        base = z(0.7 * z(stage1) + 0.3 * GH(hz))
        res[nm] = z(z((1 - w) * base + w * P) + 1.5 * polish + 1.0 * Tt)
    return res


out_t, pools_t = chain()
log("family blends 161 / 214 / 215 / 226 / 227 / 237 done")
GHt = gh_term()
new_t = finals(out_t, pools_t, te.pq(rel(A.labels_nets)), GHt, te.pq(rel(A.block096)))
feed_id = (te.key >> 32).astype(np.int32); item_id = (te.key & 0xFFFFFFFF).astype(np.int32)
odir = Path(rel(A.out)); odir.mkdir(parents=True, exist_ok=True)
print(f"twins read from {TWINS}; polished students of the open solution from {GH_DIRS}")
for nm, (fname, _, _, _, expected) in CANDS.items():
    c = new_t[nm]; dst = odir / fname
    if dst.exists():
        sys.exit(f"STOP: {dst} exists")
    write_submission(feed_id, item_id, c.astype(np.float32) + rank_scores(te.off, c) * np.float32(1e-5), dst, Path(rel(A.sample)))
    if nm == "WR":
        continue
    md5 = hashlib.md5(dst.read_bytes()).hexdigest()
    verdict = "IDENTICAL to the submitted file" if md5 == expected else f"differs from the submitted file ({expected}); compare with repro/compare_submissions.py"
    print(f"FINAL {nm:3s} {dst}: {len(c)} rows, md5 {md5} -> {verdict}", flush=True)
log("done")
