#!/usr/bin/env bash
# usage: genblend.sh NAME nn-a nn-b ...  -> runs/NAME: equal-weight NN group + 0.2 · GBDT group (M > 20),
# then chg 0.02 + views 0.03 (MU=0: off, research round 22) + it_ctr 0.02 + fp 0.04 + leak (jobs/local/post16.py). Members are dirs under runs/remote/.
set -euo pipefail
cd /work/avito_ml_cup
G=runs/_groups
NAME=$1; shift
NN=(); for r in "$@"; do NN+=(--nn "runs/remote/$r"); done
mkdir -p $G
rm -rf "$G/$NAME-group" "runs/$NAME"
GB=(--gbdt runs/remote/lgb-c0123-c1n --gbdt runs/remote/r1-c0-c1leak0 --gbdt runs/remote/r1-c0-c1 --alpha 0.2 --gbdt-min-cands 20)
[ "${GBDT:-1}" = 0 ] && GB=()   # GBDT=0: NN group only (2026-11-10: the GBDT group does not help)
# HYB=20: GBDT group (alpha 0.2) only in feeds with < 20 history events (2026-11-11: +0.0002 val on both halves, two families)
[ -n "${HYB:-}" ] && GB=(--gbdt runs/remote/lgb-c0123-c1n --gbdt runs/remote/r1-c0-c1leak0 --gbdt runs/remote/r1-c0-c1 --alpha 0.2 --gbdt-max-hist "$HYB")
[ "${GBDT:-1}" = 0 ] && GB=()   # 2026-11-18: GBDT=0 now also wins over HYB (callers such as build_beta_blend.sh set HYB=20 inline)
.venv/bin/python -I scripts/blend_fixed.py "${NN[@]}" "${GB[@]}" --out "$G/$NAME-group" > "$G/$NAME-group.log" 2>&1
.venv/bin/python -I jobs/local/post16.py "$G/$NAME-group" "runs/$NAME" --lam "${LAM:-0.02}" --kappa "${KAPPA:-0.02}" --mu "${MU:-0.03}" --fp "${FP:-0.04}" > "$G/$NAME-post.log" 2>&1  # FP=0: no future-popularity term
