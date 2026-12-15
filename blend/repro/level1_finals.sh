#!/usr/bin/env bash
# LEVEL 1: stored predictions of the models -> the final submission files.  CPU only, about 2 minutes, about 2 GB of RAM.
#
#   bash repro/level1_finals.sh              (from anywhere; the script changes to the package root)
#
# Environment:  PY       python of the environment          (default .venv/bin/python)
#               OUT      output directory, must not exist   (default repro_out/level1)
#               TWINS    directory with the predictions of the 36 polished networks nn-3NNN         (default runs/remote)
# The predictions of the other networks and of the three LightGBM members are read from runs/remote (fixed in the recipe scripts).
#               GHPOL    directories with the polished students of the open solution, <student>_pol_test.parquet, space-separated
#                                                                   (default "runs/hz_hstale runs/hz_hlight")
#               KEEP=1   keep the intermediate blend directories
#               ONLY     B2 or B2h: build one of the two files
#               LEAK=0   build without the +100 term on the leak_later rows of test (step 2).  Those rows lie only in feeds that are not
#                        the last feed of their user, so the scored feeds come out identical; the md5 of blend 124 (test) and of the
#                        final files then differ from the expected ones.  Compare with repro/compare_submissions.py.
# Predictions re-scored from saved weights (level 2) are read with  TWINS=<dir holding nn-3NNN-snap/test_scores.npy>  GHPOL=<dir>.
#
# Steps (the commands of the original recipe: jobs/local/n86_f5navg_build_1119.sh -> runs/proposals/build_c89n_blend.sh ->
# runs/proposals/build_beta_blend.sh -> jobs/local/genblend.sh, and runs/agents/main/halfpop_1118.py):
#   0  beta of every member   = share of the f5 term T15s the member already carries (label-free slope)   -> scale s
#   1  scripts/blend_fixed.py      z-mean of 14 networks at fixed family shares + 0.2 * LightGBM group in feeds with < 20 history events
#   2  jobs/local/post16.py        + 0.02 z(listing changes) + 0.03 z(views) + 0.02 z(item ctr) + 0.04 z(later type-1 views) [+ 100 on leak rows]
#   3  scripts/apply_item_dynamics.py   + s * hand rule on the f5 counter at later appearances
#   4  scripts/apply_exposure.py   + 0.05 * exposure term (items shown to the same user in earlier feeds)
#   5  runs/proposals/make_c9t15.py     the hand rule replaced by the f5 model over the calibrated teacher (T15s) at scale s
#   6  w_n                         = 1 - share of the next-appearance increment (T15n - T15s) the members already carry
#   7  runs/proposals/swap_t15n.py T15s -> T15n at weight w_n
#   8  runs/agents/main/halfpop_1118.py   halves the views / item ctr / later-views terms           -> BLEND 124
#   9  repro/build_github_group.py 8 students of the open solution (base versions) -> their group file
#  10  repro/build_finals.py       the family blends 161 / 214 / 215 / 226 / 227 / 237, the group of the open solution,
#                                  the two teammates' files -> B2 and B2h
#  11  repro/late_final.sh         B2 with a smaller share of block 096 in the feeds of 28-29.09 -> blend_B2_late28_m10
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
PYBIN=${PY:-.venv/bin/python}; PY="$PYBIN -I -B"; OUT=${OUT:-repro_out/level1}; TWINS=${TWINS:-runs/remote}
GHPOL=${GHPOL:-runs/hz_hstale runs/hz_hlight}; GH=(); for d in $GHPOL; do GH+=(--github-polished "$d"); done
LK=(); [ "${LEAK:-1}" = 0 ] && LK=(--no-leak)
[ -x "$PYBIN" ] || { echo "no python at $PYBIN (set PY)"; exit 1; }
[ -e "$OUT" ] && { echo "refusing: $OUT exists"; exit 1; }
mkdir -p "$OUT"; T0=$(date +%s)
say() { echo "[$(( $(date +%s) - T0 )) s] $*"; }
drop() { [ "${KEEP:-0}" = 1 ] || rm -rf "$@"; }

# the member list of blend 124: every member of the families HEADS / S31 / F5R three times, the six F5N members once
# -> family shares HEADS 0.2 / F5R 0.2 / F5N 0.2 / S31 0.4
X3=""; for r in nn-292 nn-294 nn-331 nn-332 nn-333 nn-334 nn-311 nn-313; do X3="$X3 $r-snap $r-snap $r-snap"; done
F5N="nn-312-snap nn-314-snap nn-401-snap nn-402-snap nn-403-snap nn-404-snap"
LIST="$X3 $F5N"; NONF5="nn-184,nn-192,nn-194,nn-231,nn-233"

# ---- 0. betas -> s
UNIQ=$(printf '%s\n' $LIST | sed 's/-snap$//' | sort -u | paste -sd, -)
$PY runs/agents/f5audit_1116/b5_beta.py --students "$UNIQ" --nonf5 "$NONF5" > "$OUT/beta.log" 2>&1 || { echo "FAILED betas"; tail -5 "$OUT/beta.log"; exit 1; }
awk '/val beta/ {print $1, $NF}' "$OUT/beta.log" > "$OUT/beta_cache.txt"
sc=$($PY - "$OUT/beta_cache.txt" $LIST <<'PYEOF'
import sys
beta = {}
for line in open(sys.argv[1]):
    p = line.split()
    if len(p) == 2:
        beta[p[0] + "-snap"] = float(p[1])
members = sys.argv[2:]; k = len(members)
assert all(m in beta for m in members), "a member without beta"
print(f"{min(max(1.0 - sum(beta[m] for m in members) / k, 0.0), 1.0):.6f}")
PYEOF
)
[ -n "$sc" ] || { echo "FAILED s"; exit 1; }
say "betas of $(wc -l < "$OUT/beta_cache.txt") members -> scale s = $sc   (submitted files: 0.027400)"

# ---- 1-2. group blend + post terms
NN=(); for r in $LIST; do NN+=(--nn "runs/remote/$r"); done
GB=(--gbdt runs/remote/lgb-c0123-c1n --gbdt runs/remote/r1-c0-c1leak0 --gbdt runs/remote/r1-c0-c1 --alpha 0.2 --gbdt-max-hist 20)
$PY scripts/blend_fixed.py "${NN[@]}" "${GB[@]}" --out "$OUT/group" > "$OUT/group.log" 2>&1 || { echo "FAILED blend_fixed"; tail -5 "$OUT/group.log"; exit 1; }
rm -f "$OUT/group/submission.parquet"
$PY jobs/local/post16.py "$OUT/group" "$OUT/base" --lam 0.02 --kappa 0.02 --mu 0.03 --fp 0.04 ${LK[@]+"${LK[@]}"} > "$OUT/post.log" 2>&1 || { echo "FAILED post16"; tail -5 "$OUT/post.log"; exit 1; }
drop "$OUT/group"; rm -f "$OUT/base/submission.parquet"; say "group blend + post terms"

# ---- 3-5. hand rule at scale s, exposure, the rule replaced by T15s
W=$($PY -c "s = $sc; print(f'--up {0.2 * s:.6f} --down {-0.05 * s:.6f} --frozen {-0.45 * s:.6f} --short-up {0.3 * s:.6f}')")
$PY scripts/apply_item_dynamics.py "$OUT/base" "$OUT/full-dyn" $W > "$OUT/full-dyn.log" 2>&1 || { echo "FAILED item dynamics"; tail -5 "$OUT/full-dyn.log"; exit 1; }
$PY repro/check_f5_rule.py "$OUT/base" "$OUT/full-dyn" "$sc" >> "$OUT/full-dyn.log" 2>&1 || { echo "FAILED f5 rule check"; tail -5 "$OUT/full-dyn.log"; exit 1; }
drop "$OUT/base"; rm -f "$OUT/full-dyn/submission.parquet"
$PY scripts/apply_exposure.py "$OUT/full-dyn" "$OUT/full" --lam 0.05 > "$OUT/full-x.log" 2>&1 || { echo "FAILED exposure"; tail -5 "$OUT/full-x.log"; exit 1; }
drop "$OUT/full-dyn"; rm -f "$OUT/full/submission.parquet"
$PY runs/proposals/make_c9t15.py "$OUT/full" "$OUT/t15" "$sc" - > "$OUT/t15.log" 2>&1 || { echo "FAILED make_c9t15"; tail -5 "$OUT/t15.log"; exit 1; }
drop "$OUT/full"; rm -f "$OUT/t15/submission.parquet"; say "f5 rule, exposure, T15s"

# ---- 6-7. weight of the next-appearance increment, T15s -> T15n   (the code of runs/proposals/build_c89n_blend.sh)
wn=$($PY - $LIST <<'PYEOF'
import json, sys
import numpy as np
members = [m[:-5] if m.endswith("-snap") else m for m in sys.argv[1:]]
nonf5 = "nn-184,nn-192,nn-194,nn-231,nn-233".split(",")
a = json.load(open("runs/proposals/d15t/out/report.json"))["calibration"]["a"]
off = np.load("data/compact/test/cand_off.npy").astype(np.int64); n = len(off) - 1; cnt = np.diff(off); feed = np.repeat(np.arange(n), cnt)
def wz(x):
    x = np.nan_to_num(np.asarray(x, np.float64)); c = x - (np.bincount(feed, x, n) / cnt)[feed]
    return c / (np.sqrt(np.bincount(feed, c * c, n) / cnt)[feed] + 1e-9)
inc = (np.load("runs/proposals/d15t/out/T15n_test.npy").astype(np.float64) - np.load("runs/proposals/d15t/out/T15s_test.npy").astype(np.float64)) / a
inc = inc - (np.bincount(feed, inc, n) / cnt)[feed]
zN = np.mean([wz(np.load(f"runs/remote/{m}-snap/test_scores.npy")) for m in nonf5], 0)
tot = 0.0
for m in members:
    xd = json.load(open(f"runs/remote/{m}/run.json")).get("xfeat_dir") or ""
    if not any(k in xd for k in ("f5r", "f5n", "night_xf", "s25_xf")):
        continue
    d = wz(np.load(f"runs/remote/{m}-snap/test_scores.npy")) - zN; d = d - (np.bincount(feed, d, n) / cnt)[feed]
    tot += float((d * inc).sum() / (inc * inc).sum())
print(f"{min(max(1.0 - tot / len(members), 0.0), 1.0):.6f}")
PYEOF
)
[ -n "$wn" ] || { echo "FAILED w_n"; exit 1; }
$PY runs/proposals/swap_t15n.py "$OUT/t15" "$OUT/c89n" --s "$wn" --pc 0 > "$OUT/c89n.log" 2>&1 || { echo "FAILED swap_t15n"; tail -5 "$OUT/c89n.log"; exit 1; }
drop "$OUT/t15"; rm -f "$OUT/c89n/submission.parquet"; say "w_n = $wn   (submitted files: 0.488955)"

# ---- 8. blend 124
$PY -W ignore runs/agents/main/halfpop_1118.py "$OUT/c89n" "$OUT/blend-124" > "$OUT/blend-124.log" 2>&1 || { echo "FAILED halfpop"; tail -5 "$OUT/blend-124.log"; exit 1; }
drop "$OUT/c89n"; rm -f "$OUT/blend-124/submission.parquet"
say "blend 124: md5 val $(md5sum < "$OUT/blend-124/val_scores.npy" | cut -c1-8) (expected a70e6bd2), test $(md5sum < "$OUT/blend-124/test_scores.npy" | cut -c1-8) (expected 9f60f0dc)"

# ---- 9-10. the group of the open solution, the finals
$PY repro/build_github_group.py --out "$OUT/github_group" > "$OUT/github_group.log" 2>&1 || { echo "FAILED github group"; tail -5 "$OUT/github_group.log"; exit 1; }
say "$(tail -1 "$OUT/github_group.log")"
$PY -u repro/build_finals.py --twins "$TWINS" --blend124 "$OUT/blend-124" --github-base "$OUT/github_group/hz31_test.parquet" \
    ${GH[@]+"${GH[@]}"} --out "$OUT/finals" ${ONLY:+--only "$ONLY"} --wr-out "$OUT/wr_without_096.parquet" 2>&1 | tee "$OUT/finals.log" | grep -E "^(FINAL|twins|STOP|Traceback|.*Error)"
[ "${PIPESTATUS[0]}" -eq 0 ] || { echo "FAILED finals"; tail -5 "$OUT/finals.log"; exit 1; }
if [ "${ONLY:-B2}" = B2 ]; then PY="$PYBIN" OUT="$OUT" bash repro/late_final.sh || exit 1; fi
say "LEVEL 1 DONE -> $OUT/finals"
