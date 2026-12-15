#!/bin/bash
# Option: train teacher 15 instead of taking its scores from the archive. 52 networks in 15 generations: a generation is trained on the average of the
# scores of earlier networks, then scores train itself. 7.5-8 days on one RTX 4090 with two networks on the card. After step 2, before step 3.
TEACHER15=rebuild; source "$(dirname "$0")/common.sh"
chain() { python3 -I "$PYD/teacher15_chain.py" "$@"; }
t15_folder
ALL=("${CHUNKS[@]}" val test); SPL=$(each --split "${ALL[@]}")
# item vectors of generations 12-15: item2vec, audience (both from step 2) and two GPSD models started from item2vec (the video card)
gpsd() {      # gpsd NAME OPTIONS...
  local out=$1; shift
  if [ "${DRY_RUN:-0}" != 1 ] && [ ! -e "$WORK/done/$out" ]; then rm -rf "${WORK:?}/runs/${out:?}"; fi                    # an interrupted attempt
  step "$out" in_work env CUDA_VISIBLE_DEVICES="${GPUS%% *}" "$PY" -I "$S1/scripts/pretrain_ids.py" $SPL --init runs/i2v_model --epochs 2 --batch 256 --negatives 4096 "$@" --out "runs/$out"; }
gpsd gpsd_model_full
gpsd gpsd2_model_full --all-action 16
for t in i2v:i2v_model gpsd:gpsd_model_full gpsd2:gpsd2_model_full aud:aud_model; do
  name=${t%%:*}; tables=${name}_tables; [ "${name#gpsd}" != "$name" ] && tables=${name}_tables_full
  for s in "${ALL[@]}"; do step "t15_${name}_tables_$s" in_work "$PY" -I "$S1/scripts/build_i2v_tables.py" "runs/${t#*:}" "runs/$tables" "data/compact/$s"; done
done
step t15_trainer chain trainer --solution1 "$S1" --work "$WORK"
[ "$TRIAL" = 1 ] && step t15_trial_links chain alias --work "$WORK"
train_t15() { local extra=(); [ "$TRIAL" = 1 ] && extra=(--trial-minutes "$TRIAL_MINUTES")
  step "t15_net_$1" env OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES="$2" "$PY" -I "$PYD/teacher15_chain.py" train "$1" --solution1 "$S1" --work "$WORK" "${extra[@]}"; }
score_t15() {
  if [ "${DRY_RUN:-0}" != 1 ] && [ ! -e "$WORK/done/t15_scores_$1" ]; then rm -rf "${WORK:?}/runs/t15_scores/${1:?}"; fi  # an interrupted attempt
  step "t15_scores_$1" in_work env CUDA_VISIBLE_DEVICES="$2" "$PY" -I "$S1/scripts/rescore_nn.py" --run "runs/$1" --skip-test $(each --score-split "${CHUNKS[@]}") --out "runs/t15_scores/$1"; }
average() {   # average TEACHER: mean of the z-scores of its members; teacher 13 also on test (nn-176 learns from it there)
  local t=$1 m runs=() splits; splits=$(each --split "${CHUNKS[@]}")
  for m in $(chain members "$t"); do runs+=(--run "runs/t15_scores/$m"); done
  if [ "$t" = teacher13 ]; then splits+=$(each --split test); for m in $(chain members "$t"); do ln -sfn "../../$m/test_scores_snap.npy" "$WORK/runs/t15_scores/$m/test_scores.npy" || return 1; done; fi
  in_work "$PY" -I "$S1/scripts/make_teacher.py" $splits "${runs[@]}" --out "runs/$t"; }
for ((g = 1; g <= 15; g++)); do
  names=$(chain list "$g" $([ "$TRIAL" = 1 ] && echo --one-per-recipe))
  if [ -n "$names" ]; then lanes train_t15 $names || exit 1; lanes score_t15 $names || exit 1; fi
  for t in $(chain ready "$g"); do step "t15_$t" average "$t"; done
done
