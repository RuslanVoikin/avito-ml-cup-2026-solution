"""hz_polish_compose (research_1123, 29.11): the polished GitHub students after the pull - displacement, dose, placebos, candidate file.

    flock runs/agents/heavy.lock nice -n 10 .venv/bin/python -I runs/agents/research_1123/hzpol/hz_polish_compose.py \
        [--pol-dir runs/hz_hpol] [--suffix _pol] [--write] [--lam 2.0] [--stand-in]

The group in the record mix (hz31) is a fixed weighting of 8 students (z within feed):
    hz31 = z((3 * f5_only + as_is) / 4),  f5_only = (2 * full_f5 + light_f5) / 3,  as_is = (2 * full + light) / 3.
With polished copies of some or all members (files <pol-dir>/<member><suffix>_{val,test}.parquet):
    G0 = the group of the originals, G1 = the same with every polished member swapped in, D = G1 - G0 (the displacement),
    candidate(lam) = z(G0 + lam * D);  lam 1 = the plain swap, lam 2 = "one more displacement" (our polish recipe).
Val (scored-like feeds; Tuesday / Thursday separately): members, the group at each lam, the reverse sign, two placebos (a seed
difference scaled to the same size; D with a random sign per feed), the yardstick mix 0.7 * our record + 0.3 * group.
Test: correlations with our file, the label-net file and record 148, share of feeds whose first place changes in the final mix, the overlap
with OUR polish direction, and the quadratic-mix forecast.
The rule lam (pre-registered): 0.09 / rms(D) on the scored test feeds, kept inside [1, 3].
--write stores the test file of the group at the rule lam (and at --lam if given) in runs/agents/research_1123/hzpol/out/ in the
format of runs/merge_hz/hz31_test.parquet, for merge_blend.py.  --stand-in runs the mechanics on files that exist today (the
"no feed context" students play the polished copies of the two full f5 students): a self-test, not a result.
"""
import argparse
import os
import sys

import numpy as np
import polars as pl

ROOT = "/work/avito_ml_cup"
sys.path.insert(0, f"{ROOT}/runs/agents/main/session_1128")
from readlib import R, te, va  # noqa: E402

HERE = f"{ROOT}/runs/agents/research_1123/hzpol"
STUDENTS = {"full": ["hz_stage1/hz_s961", "hz_h3/hz_s962"], "full_f5": ["hz_stage1/hz_s961f", "hz_h3/hz_s962f"],
            "light": ["hz_stage1b/hz_p961", "hz_h4/hz_p962"], "light_f5": ["hz_stage1b/hz_p961f", "hz_h4/hz_p962f"]}
WEIGHT = {"full_f5": 0.25, "light_f5": 0.125, "full": 1 / 12, "light": 1 / 24}         # weight of ONE member of the kind in hz31
LAMS = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0)
RECORD_W = np.array([0.7 * 0.58, 0.7 * 0.42, 0.30])                                     # ours, label nets, GitHub in record 148

parser = argparse.ArgumentParser()
parser.add_argument("--pol-dir", default=f"{R}/hz_hpol")
parser.add_argument("--suffix", default="_pol")
parser.add_argument("--write", action="store_true")
parser.add_argument("--lam", type=float, default=None)
parser.add_argument("--stand-in", action="store_true")
args = parser.parse_args()
STAND_IN = {"hz_s961f": "hz_h7/hz_s961d", "hz_s962f": "hz_h7/hz_s962d"}
name_of = lambda stem: stem.split("/")[1]
KIND = {name_of(stem): kind for kind, stems in STUDENTS.items() for stem in stems}


def polished_file(name, split):
    if args.stand_in:
        return f"{R}/{STAND_IN[name]}_{split}.parquet" if name in STAND_IN else None
    return f"{args.pol_dir}/{name}{args.suffix}_{split}.parquet"


def group_raw(z_of):
    kind = {k: np.mean([z_of[name_of(stem)] for stem in stems], 0) for k, stems in STUDENTS.items()}
    return (3 * (2 * kind["full_f5"] + kind["light_f5"]) / 3 + (2 * kind["full"] + kind["light"]) / 3) / 4


def rms(sp, x):
    rows = sp.scored[sp.feed]
    return float(np.sqrt(np.mean(x[rows] ** 2)))


def feed_corr(sp, a, b):
    return sp.corr(sp.z(a), sp.z(b))


stamp = np.load(f"{ROOT}/data/compact/val/timestamp.npy").astype(np.int64)
day = (stamp + 3 * 3600) // 86400
tue, thu = va.scored & (day == day.min()), va.scored & (day == day.min() + 2)
n_scored = int(va.scored.sum())


def paired(candidate, reference_nd):
    """Mean, standard error, Tuesday and Thursday means of the per-feed NDCG difference on scored-like val feeds."""
    d = va.nd(candidate) - reference_nd
    return float(d[va.scored].mean()), float(d[va.scored].std(ddof=1) / np.sqrt(n_scored)), float(d[tue].mean()), float(d[thu].mean())


def fmt(stat):
    return f"{stat[0]:+.5f} ± {stat[1]:.5f} (t {stat[0] / max(stat[1], 1e-12):+.1f}; Tue {stat[2]:+.5f}, Thu {stat[3]:+.5f})"


# ---------------------------------------------------------------------------------------------------------------- members
data = {}
for label, sp in (("val", va), ("test", te)):
    orig = {name_of(stem): sp.pq(f"{R}/{stem}_{label}.parquet") for stems in STUDENTS.values() for stem in stems}
    pol = {}
    for name in orig:
        f = polished_file(name, label)
        if f and os.path.exists(f):
            pol[name] = sp.pq(f)
    data[label] = (orig, pol)
names_pol = sorted(data["val"][1])
if sorted(data["test"][1]) != names_pol:
    raise SystemExit(f"polished files differ between val {names_pol} and test {sorted(data['test'][1])}")
covered = sum(WEIGHT[KIND[n]] for n in names_pol)
print(f"{'STAND-IN SELF-TEST (not a result) - ' if args.stand_in else ''}polished members found: {len(names_pol)} of 8 "
      f"({', '.join(names_pol) or 'none'}); they hold {covered:.3f} of the group weight")
if not names_pol:
    raise SystemExit("no polished file found: nothing to compose")

print("\nmembers on val (scored-like feeds): original -> polished")
orig, pol = data["val"]
for name in names_pol:
    base_nd = va.nd(orig[name])
    print(f"  {name:10s} weight {WEIGHT[KIND[name]]:.3f}  {base_nd[va.scored].mean():.5f} -> {va.nd(pol[name])[va.scored].mean():.5f}  "
          f"{fmt(paired(pol[name], base_nd))}  rms move {rms(va, pol[name] - orig[name]):.3f} z, corr {va.corr(orig[name], pol[name]):.4f}")
pairs = [(a, b) for i, a in enumerate(names_pol) for b in names_pol[i + 1:]]
if pairs:
    moves = {s: {n: data[s][1][n] - data[s][0][n] for n in names_pol} for s in ("val", "test")}
    same = [(a, b) for a, b in pairs if KIND[a] == KIND[b]]
    for s, sp in (("val", va), ("test", te)):
        every = np.mean([feed_corr(sp, moves[s][a], moves[s][b]) for a, b in pairs])
        twins = np.mean([feed_corr(sp, moves[s][a], moves[s][b]) for a, b in same]) if same else float("nan")
        print(f"  {s}: within-feed correlation between the members' own moves: all pairs {every:+.3f}, seed twins {twins:+.3f} "
              f"(a common correction gives a clear plus; independent noise gives 0)")
    seed_moves = {k: va.pq(f"{R}/{stems[1]}_val.parquet") - va.pq(f"{R}/{stems[0]}_val.parquet") for k, stems in STUDENTS.items()}
    kinds = list(seed_moves)
    ref = np.mean([feed_corr(va, seed_moves[a], seed_moves[b]) for i, a in enumerate(kinds) for b in kinds[i + 1:]])
    print(f"  reference, val: the same correlation between seed differences (seed 962 - seed 961) of different member kinds {ref:+.3f}")

# ---------------------------------------------------------------------------------------------------------------- the group
G0, G1, D = {}, {}, {}
for label, sp in (("val", va), ("test", te)):
    orig, pol = data[label]
    G0[label] = sp.z(group_raw(orig))
    stored = sp.pq(f"{R}/merge_hz/hz31_{label}.parquet")
    gap = float(np.abs(G0[label] - stored).max())
    if gap > 1e-6:
        raise SystemExit(f"{label}: the group rebuilt from the members differs from runs/merge_hz/hz31 by {gap:.2e}")
    G1[label] = sp.z(group_raw({**orig, **pol}))
    D[label] = G1[label] - G0[label]
    print(f"\n{label}: group rebuilt = stored hz31 (max diff {gap:.1e}); displacement rms {rms(sp, D[label]):.4f} z on scored feeds, "
          f"corr(G0, G1) {sp.corr(G0[label], G1[label]):.4f}")
candidate = lambda label, lam: (va if label == "val" else te).z(G0[label] + lam * D[label])
lam_rule = float(np.clip(0.09 / max(rms(te, D["test"]), 1e-9), 1.0, 3.0))
print(f"rule lam = 0.09 / rms(D on scored test feeds) = {0.09 / max(rms(te, D['test']), 1e-9):.2f} -> kept inside [1, 3]: {lam_rule:.2f}")

base_nd = va.nd(G0["val"])
print(f"\nGROUP on val, scored-like feeds: hz31 {base_nd[va.scored].mean():.5f}")
curve = {}
for lam in sorted(set(LAMS) | {round(lam_rule, 2)} | ({args.lam} if args.lam else set())):
    curve[lam] = paired(candidate("val", lam), base_nd)
    print(f"  lam {lam:4.2f}: {fmt(curve[lam])}{'   <- rule' if abs(lam - round(lam_rule, 2)) < 1e-9 else ''}")
best_tue, best_thu = max(LAMS, key=lambda lam: curve[lam][2]), max(LAMS, key=lambda lam: curve[lam][3])
honest = (curve[best_tue][3] + curve[best_thu][2]) / 2
print(f"  honest dose: lam picked on Tuesday ({best_tue}) read on Thursday, and the reverse ({best_thu}): {honest:+.5f}")
reverse = {lam: paired(candidate("val", -lam), base_nd) for lam in (1.0, 2.0)}
print(f"  reverse sign: lam -1 {fmt(reverse[1.0])}; lam -2 {fmt(reverse[2.0])}")

# placebo 1: a seed difference of the same size (the group of the seed-962 members minus the group of all 8)
orig = data["val"][0]
twin = {name_of(stems[0]): orig[name_of(stems[1])] for stems in STUDENTS.values()}
seed_d = va.z(group_raw({**orig, **twin})) - G0["val"]
seed_d *= rms(va, D["val"]) / max(rms(va, seed_d), 1e-12)
placebo_seed = {lam: paired(va.z(G0["val"] + lam * seed_d), base_nd) for lam in (1.0, 2.0)}
print(f"  placebo, seed difference scaled to the size of D: lam 1 {fmt(placebo_seed[1.0])}; lam 2 {fmt(placebo_seed[2.0])}")
# placebo 2: D with a random sign per feed
sign = np.random.default_rng(0).choice([-1.0, 1.0], va.n)[va.feed]
placebo_sign = {lam: paired(va.z(G0["val"] + lam * sign * D["val"]), base_nd) for lam in (1.0, 2.0)}
print(f"  placebo, D with a random sign per feed:           lam 1 {fmt(placebo_sign[1.0])}; lam 2 {fmt(placebo_sign[2.0])}")

# ---------------------------------------------------------------------------------------------------------------- the mix
ours_val = va.npy(f"{R}/blend-237-main-120tpol0.05/val_scores.npy")
mix_nd = va.nd(va.z(0.7 * ours_val + 0.3 * G0["val"]))
print(f"\nYARDSTICK MIX on val (0.7 our record + 0.3 group; the label-net family has no clean val): {mix_nd[va.scored].mean():.5f}")
mix_curve = {}
for lam in sorted(set((1.0, 2.0, 3.0)) | {round(lam_rule, 2)}):
    mix_curve[lam] = paired(va.z(0.7 * ours_val + 0.3 * candidate("val", lam)), mix_nd)
    print(f"  group at lam {lam:4.2f}: {fmt(mix_curve[lam])}")

# our own polish direction: one displacement of our 161 blend (blend 225 = 215 + one more displacement)
ours_d = {"val": va.npy(f"{R}/blend-225-main-161pol-D20/val_scores.npy") - va.npy(f"{R}/blend-215-main-161pol/val_scores.npy"),
          "test": te.npy(f"{R}/blend-225-main-161pol-D20/test_scores.npy") - te.npy(f"{R}/blend-215-main-161pol/test_scores.npy")}
print(f"\noverlap with OUR polish direction (within-feed correlation of the two displacements): val {feed_corr(va, D['val'], ours_d['val']):+.3f}, "
      f"test {feed_corr(te, D['test'], ours_d['test']):+.3f}   (near 0 = an independent correction; a clear plus = the mix already carries part of it)")

# coordinate along our polish direction (p82): 0 = our unpolished 161 blend, 1 = polished once; record 148 sits at +0.17
axis_base = te.npy(f"{R}/blend-161-main-lffB/test_scores.npy")
axis = te.npy(f"{R}/blend-215-main-161pol/test_scores.npy") - axis_base
axis_rows = te.scored[te.feed]
coordinate = lambda x: float(((x - axis_base)[axis_rows] * axis[axis_rows]).sum() / (axis[axis_rows] ** 2).sum())
print(f"coordinate on OUR polish axis (test; our unpolished blend 0, our record +1.9): group {coordinate(G0['test']):+.2f}, "
      + ", ".join(f"lam {lam:.2f} {coordinate(candidate('test', lam)):+.2f}" for lam in sorted({1.0, 2.0, round(lam_rule, 2)}))
      + "   (val mixes gain a little when their coordinate rises, +0.0003...+0.0006 ± 0.0004 at the record's share: p82 / p83)")

# ---------------------------------------------------------------------------------------------------------------- test side
ours_test = te.npy(f"{R}/blend-237-main-120tpol0.05/test_scores.npy")
labelnets_test = te.pq(f"{R}/team_mix/blend-cb9x3-ft-cb12h.parquet")
base_mix_test = te.npy(f"{R}/team_mix/mix_w042/test_scores.npy")
record_test = te.npy(f"{R}/merge_hz/mix137_hz31_w030/test_scores.npy")
rebuilt = te.z(0.7 * base_mix_test + 0.3 * G0["test"])
print(f"\nTEST: record 148 rebuilt from its parts: corr with the stored file {te.corr(rebuilt, record_test):.6f}")
first = lambda x: np.maximum.reduceat(x, te.off[:-1])


def first_place_changes(a, b):
    """Share of scored test feeds whose first place differs between two score vectors."""
    top_a, top_b = a == first(a)[te.feed], b == first(b)[te.feed]
    same = np.add.reduceat((top_a & top_b).astype(np.int64), te.off[:-1]) > 0
    return float(1 - same[te.scored].mean())


rho0 = np.array([te.corr(G0["test"], ours_test), te.corr(G0["test"], labelnets_test)])
print(f"  hz31: corr with ours {rho0[0]:.4f}, with the label nets {rho0[1]:.4f}, with record 148 {te.corr(G0['test'], record_test):.4f}")
forecast = {}
for lam in sorted(set((1.0, 2.0)) | {round(lam_rule, 2)}):
    c = candidate("test", lam)
    rho = np.array([te.corr(c, ours_test), te.corr(c, labelnets_test)])
    final = te.z(0.7 * base_mix_test + 0.3 * c)
    forecast[lam] = rho - rho0
    print(f"  lam {lam:4.2f}: corr with ours {rho[0]:.4f} ({rho[0] - rho0[0]:+.4f}), with the label nets {rho[1]:.4f} ({rho[1] - rho0[1]:+.4f}); "
          f"final mix vs record 148: corr {te.corr(final, rebuilt):.5f}, first place changes in {100 * first_place_changes(final, rebuilt):.1f} % of scored feeds, "
          f"mix coordinate {coordinate(rebuilt):+.2f} -> {coordinate(final):+.2f}")

# quadratic model of the mix (p80): level = sum w L + kappa * sum_{i != j} w_i w_j (1 - rho_ij); only the GitHub member changes
w = RECORD_W / RECORD_W.sum()
gain_val = curve[round(lam_rule, 2)][0]
print(f"\nFORECAST for the three-family mix at the rule lam {lam_rule:.2f} (group val change {gain_val:+.5f}; val -> public transfer of our "
      f"polish gains was 0.5...0.85):")
for transfer in (0.5, 0.7, 0.85):
    line = []
    for kappa in (0.075, 0.097, 0.12):
        delta = w[2] * transfer * gain_val - 2 * kappa * w[2] * float(w[:2] @ forecast[round(lam_rule, 2)])
        line.append(f"kappa {kappa:.3f}: {delta:+.5f}")
    print(f"  transfer {transfer:.2f}: " + ", ".join(line))

# ---------------------------------------------------------------------------------------------------------------- verdict
g_rule, g_one = curve[round(lam_rule, 2)], curve[1.0]
rev = reverse[2.0 if lam_rule >= 1.5 else 1.0]
checks = {"group at the rule lam >= +0.0005": g_rule[0] >= 0.0005, "its t >= 1.5": g_rule[0] / max(g_rule[1], 1e-12) >= 1.5,
          "both val days >= 0": g_rule[2] >= 0 and g_rule[3] >= 0, "plain swap (lam 1) > 0": g_one[0] > 0,
          "reverse sign < 0": rev[0] < 0, "placebos not above +1 se": all(p[lam][0] <= p[lam][1] for p in (placebo_seed, placebo_sign) for lam in (1.0, 2.0)),
          "mix yardstick at the rule lam >= 0": mix_curve[round(lam_rule, 2)][0] >= 0}
print("\nPRE-REGISTERED READ (README):")
for label, ok in checks.items():
    print(f"  {'yes' if ok else 'NO '}  {label}")
verdict = "PASS" if all(checks.values()) else ("WEAK" if g_rule[0] > 0 and g_one[0] > 0 and checks["reverse sign < 0"] else "FAIL")
print(f"VERDICT: {verdict}" + ("  (stand-in self-test: the verdict only shows that the rule runs)" if args.stand_in else ""))
print({"PASS": "  -> one public probe: record 148 with hz31 replaced by the file below (merge_blend.py, same weights)",
       "WEAK": "  -> no public slot; keep as a second-final ingredient only if the plain swap is also positive on both days",
       "FAIL": "  -> closed: the polish does not carry over to this family"}[verdict])

if args.write:
    os.makedirs(f"{HERE}/out", exist_ok=True)
    feed_id, item_id = (te.key >> 32).astype(np.int32), (te.key & 0xFFFFFFFF).astype(np.int32)
    for lam in sorted({round(lam_rule, 2)} | ({args.lam} if args.lam else set())):
        tag = f"hz31{'standin' if args.stand_in else 'pol'}{len(names_pol)}_L{int(round(lam * 10)):02d}"
        out = f"{HERE}/out/{tag}_test.parquet"
        pl.DataFrame({"feed_id": feed_id, "item_id": item_id, "score": candidate("test", lam)}).write_parquet(out)
        print(f"written {out}\n  build: .venv/bin/python -I runs/agents/main/session_1122/merge_blend.py runs/team_mix/mix_w042 {out} 0.3 "
              f"<OUT_DIR>   (as record 148 = runs/merge_hz/mix137_hz31_w030)")
