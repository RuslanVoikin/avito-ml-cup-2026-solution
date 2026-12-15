#!/bin/bash
# Step 3: three networks taught by teacher 15; their average on train is teacher 16.
source "$(dirname "$0")/common.sh"
if [ "$TEACHER15" = rebuild ]; then bash "$FS/03a_teacher15.sh" || exit 1; else t15_folder; fi
TEACHERS16="nn-184 nn-192 nn-194"; CLEAN=runs/multi_clean_tables
[ "$TRIAL" = 1 ] && step trial_links python3 -I "$PYD/net_recipe.py" alias "$RJ" --work "$WORK"
lanes train_net $(nets reference) || exit 1
score_train() {   # score_train NAME GPU: scores of every train chunk with the clean tables
  local m=$1 tables=$CLEAN; [ "$m" = nn-194 ] && tables=$CLEAN,runs/aud_small_tables
  if [ "${DRY_RUN:-0}" != 1 ] && [ ! -e "$WORK/done/train_scores_$m" ]; then rm -rf "${WORK:?}/runs/${m:?}-trc"; fi      # an interrupted attempt
  step "train_scores_$m" in_work env CUDA_VISIBLE_DEVICES="$2" "$PY" -I "$S1/scripts/rescore_nn.py" --run "runs/$m" --skip-test $(each --score-split "${CHUNKS[@]}") --i2v-dir "$tables" --out "runs/$m-trc"; }
lanes score_train $TEACHERS16 || exit 1
step teacher16 in_work "$PY" -I "$S1/scripts/make_teacher.py" $(each --split "${CHUNKS[@]}") $(for m in $TEACHERS16; do printf -- '--run runs/%s-trc ' "$m"; done) --out runs/teacher16
