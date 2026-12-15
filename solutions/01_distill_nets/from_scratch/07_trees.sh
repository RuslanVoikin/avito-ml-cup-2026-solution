#!/bin/bash
# Step 7 (CPU): three LightGBM models and their predictions. The scripts read data/features of the current folder, so they run in $WORK/gbdt.
source "$(dirname "$0")/common.sh"
G="$WORK/gbdt"; C=("${CHUNKS[@]:0:4}")                      # one model sees four chunks of train, two models the first one
in_gbdt() { env -C "$G" "$@"; }
links() { mkdir -p "$G/data" && ln -sfn ../../data/compact "$G/data/compact" && ln -sfn ../sample_submission.parquet "$G/sample_submission.parquet"; }
step trees_links links
for s in "${C[@]}" val test; do step "trees_features_$s" in_gbdt "$PY" -I -c "from avito.features import features_file; print(features_file('data/compact/$s'))"; done
step trees_collab in_gbdt "$PY" -I "$S1/scripts/build_collab.py" --compact data/compact --out data/features
ROUNDS=(); [ "$TRIAL" = 1 ] && ROUNDS=(--rounds "$TRIAL_ROUNDS")
tree() { local name=$1; shift
  if [ "${DRY_RUN:-0}" != 1 ] && [ ! -e "$WORK/done/tree_$name" ]; then rm -rf "${G:?}/runs/${name:?}"; fi                  # an interrupted attempt
  step "tree_$name" in_gbdt "$PY" -I "$S1/scripts/train_lgb.py" "$@" --extra c1 "${ROUNDS[@]}" --out "runs/$name"; }
tree lgb-c0123-c1n $(each --train "${C[@]}") --nuisance leak_later
tree r1-c0-c1 $(each --train "${C[0]}") --drop leak_later
tree r1-c0-c1leak $(each --train "${C[0]}")
predict() { local model=$1 name=$2; shift 2
  if [ "${DRY_RUN:-0}" != 1 ] && [ ! -e "$WORK/done/tree_predict_$name" ]; then rm -rf "${G:?}/predictions/${name:?}"; fi
  step "tree_predict_$name" in_gbdt "$PY" -I "$S1/scripts/predict_lgb.py" --run "runs/$model" $(each --split val test) --extra c1 --threads "$THREADS" "$@" --out "predictions/$name"; }
predict lgb-c0123-c1n lgb-c0123-c1n --zero leak_later
predict r1-c0-c1 r1-c0-c1
predict r1-c0-c1leak r1-c0-c1leak0 --zero leak_later
