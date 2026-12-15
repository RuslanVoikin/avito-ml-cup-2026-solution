#!/usr/bin/env bash
# The #89 recipe generalised for members that carry part of the T15n increment (2026-11-17 ~01:15 MSK; for the f5n students
# nn-312 / 314 of the s29 family, distilled from teacherT15n):
#   β-rule blend (runs/proposals/build_beta_blend.sh: T15s at s = 1 - Σ w β, β = share of T15s each member carries)
#   -> + the T15n increment (T15n - T15s)/a at weight w_n = 1 - Σ_j w_j β_n,j, where β_n,j = label-free within-feed slope of
#      (z_j - mean z of the non-f5 members) on the increment, measured label-free on the TEST rows (f5 students without next columns carry ≈ 0.02-0.03 there; 0.05-0.12 on val, which is poor in next appearances;
#      so for the #89 composition w_n ≈ 0.98 ≈ the 1.0 used in #89; f5n students are expected to carry much more)
#   -> optional --pc 0.1 (OFF by default: the final is without pc) -> verify -> $CAND_DIR/NAME-c89n.parquet
#   bash runs/proposals/build_c89n_blend.sh NAME member-snap [member-snap ...]      (env PC=0.1 to add the post-cutoff boost)
set -uo pipefail
cd /work/avito_ml_cup
NAME=$1; shift; CAND_DIR=${CAND_DIR:-runs/submit/candidates_1117}; PC=${PC:-0}; mkdir -p "$CAND_DIR"
CAND_DIR=runs/_groups bash runs/proposals/build_beta_blend.sh "$NAME" "$@" || { echo "FAILED beta $NAME"; exit 1; }
rm -f "runs/_groups/$NAME.parquet"
wn=$(nice -n 10 .venv/bin/python -I - "$@" <<'PY'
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
tot = 0.0; parts = []
for m in members:
    xd = json.load(open(f"runs/remote/{m}/run.json")).get("xfeat_dir") or ""
    if not any(k in xd for k in ("f5r", "f5n", "night_xf", "s25_xf")):
        continue
    d = wz(np.load(f"runs/remote/{m}-snap/test_scores.npy")) - zN; d = d - (np.bincount(feed, d, n) / cnt)[feed]
    b = float((d * inc).sum() / (inc * inc).sum()); tot += b; parts.append(f"{m}:{b:.3f}")
wn = min(max(1.0 - tot / len(members), 0.0), 1.0)
print(f"{wn:.6f}")
print(" ".join(parts), file=sys.stderr)
PY
)
[ -n "$wn" ] || { echo "FAILED beta_n $NAME"; exit 1; }
nice -n 10 .venv/bin/python -I runs/proposals/swap_t15n.py "runs/$NAME-t15" "runs/$NAME-c89n" --s "$wn" --pc "$PC" > "runs/_groups/$NAME-c89n.log" 2>&1 || { echo "FAILED swap $NAME"; exit 1; }
cp "runs/$NAME-c89n/submission.parquet" "$CAND_DIR/$NAME-c89n.parquet"
v=$(python3 -I -c "import json; print(round(json.load(open('runs/$NAME-c89n/run.json'))['val'], 5))")
chk=$(nice -n 10 .venv/bin/python -I runs/proposals/verify_batch.py "$CAND_DIR/$NAME-c89n.parquet" --ref runs/submit/submission_89.parquet 2>&1 | tail -1 | cut -c1-200)
echo "$NAME-c89n: increment weight w_n $wn, pc $PC, val $v | $chk"
