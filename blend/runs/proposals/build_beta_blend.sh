#!/usr/bin/env bash
# Generic beta-rule blend builder (2026-11-16): the #77-exact pipeline (genblend HYB 20 FP 0.04 -> f5 rule x s ->
# exposure 0.05 -> T15s swap at s) with the STRUCTURAL scale s = 1 - sum_j w_j beta_j (w_j = 1/k per listed member, repeats allowed;
# beta_j = label-free val share of T15s carried by f5 student j, runs/agents/f5audit_1116/b5_beta.py; non-f5 members beta 0).
# f5 members = run.json xfeat_dir naming an f5 table (f5r / f5n / night_xf / s25_xf). Betas are cached in runs/beta_cache.txt.
#   bash runs/proposals/build_beta_blend.sh NAME member-snap [member-snap ...]   -> runs/NAME-t15 (+ candidates copy in $CAND_DIR)
set -uo pipefail
cd /work/avito_ml_cup
NAME=$1; shift; CACHE=runs/beta_cache.txt; touch "$CACHE"
CAND_DIR=${CAND_DIR:-runs/submit/candidates_1117}; mkdir -p "$CAND_DIR"
need=()
for m in $(printf '%s\n' "$@" | sort -u); do
  r=${m%-snap}
  python3 -I -c "import json, sys; d = json.load(open('runs/remote/$r/run.json')).get('xfeat_dir') or ''; sys.exit(0 if any(k in d for k in ('f5r', 'f5n', 'night_xf', 's25_xf')) else 1)" || continue
  grep -q "^$r " "$CACHE" || need+=("$r")
done
if [ ${#need[@]} -gt 0 ]; then
  list=$(IFS=,; echo "${need[*]}")
  nice -n 19 env OMP_NUM_THREADS=1 .venv/bin/python -I runs/agents/f5audit_1116/b5_beta.py --students "$list" 2>/dev/null \
    | awk '/val beta/ {print $1, $NF}' >> "$CACHE"
fi
sc=$(python3 -I - "$@" <<'PY'
import os, sys
beta = {}
for line in open("runs/beta_cache.txt"):
    p = line.split()
    if len(p) == 2: beta[p[0] + "-snap"] = float(p[1])
members = sys.argv[1:]; k = len(members)
floor = float(os.environ.get("S_FLOOR", "0.5"))   # 11-17: env S_FLOOR (default 0.5 = unchanged); 0 for all-f5-aware "latest-only" blends
print(f"{min(max(1.0 - sum(beta.get(m, 0.0) for m in members) / k, floor), 1.0):.6f}")
PY
)
W=$(python3 -c "s = $sc; print(f'--up {0.2 * s:.6f} --down {-0.05 * s:.6f} --frozen {-0.45 * s:.6f} --short-up {0.3 * s:.6f}')")
rm -rf "runs/$NAME-base" "runs/$NAME-full-dyn" "runs/$NAME-full" "runs/$NAME-t15"
HYB=20 FP=0.04 bash jobs/local/genblend.sh "$NAME-base" "$@" > "runs/_groups/$NAME-genblend.out" 2>&1 \
  && .venv/bin/python -I scripts/apply_item_dynamics.py "runs/$NAME-base" "runs/$NAME-full-dyn" $W > "runs/_groups/$NAME-full-dyn.log" 2>&1 \
  && .venv/bin/python -I scripts/apply_exposure.py "runs/$NAME-full-dyn" "runs/$NAME-full" --lam 0.05 > "runs/_groups/$NAME-full-x.log" 2>&1 \
  && .venv/bin/python -I runs/proposals/make_c9t15.py "runs/$NAME-full" "runs/$NAME-t15" "$sc" - > "runs/_groups/$NAME-t15.log" 2>&1 \
  || { echo "FAILED $NAME"; exit 1; }
rm -rf "runs/$NAME-full-dyn" "runs/$NAME-base"
cp "runs/$NAME-t15/submission.parquet" "$CAND_DIR/$NAME.parquet"
echo "$NAME: $# members, s_beta $sc, val $(python3 -I -c "import json; print(round(json.load(open('runs/$NAME-t15/run.json'))['val'], 5))"), md5 $(md5sum < "$CAND_DIR/$NAME.parquet" | cut -c1-12)"
