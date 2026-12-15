#!/bin/bash
# Step 1 (CPU): our 19 f5 columns for every candidate row, with the code of solution 1:
# raw data -> compact arrays -> random-order feeds of train -> 15 f5 dynamics columns -> + 4 next-appearance columns.
source "$(dirname "$0")/common.sh"
D="$WORK/compact"; T=(); for c in "${CHUNKS[@]}"; do T+=("$D/$c"); done
for s in val test; do step "compact_$s" "$PYF" -I "$S1/scripts/prepare.py" --data "$AVITO_DATA" --out "$D" --split $s; done
for ((k = 0; k < TRAIN_CHUNKS; k++)); do
  step "compact_${CHUNKS[$k]}" "$PYF" -I "$S1/scripts/prepare.py" --data "$AVITO_DATA" --out "$D" --split "train:$((k * 64))-$((k * 64 + 63))"; done
step random_order_feeds "$PYF" -I "$S1/runs/proposals/r15_randomized_feeds.py" --out "$WORK/randp" --val "$D/val" --test "$D/test" --train "${T[@]}" --sample 100000
if [ "$KEEP" != 1 ] && [ "${DRY_RUN:-0}" != 1 ]; then      # only the step above reads the train embeddings (~31 GB)
  for c in "${CHUNKS[@]}"; do rm -f "${WORK:?}/compact/${c:?}/emb.npy" "${WORK:?}/compact/${c:?}/emb_inv_norm.npy"; done; fi
step f5_columns "$PYF" -I "$S1/scripts/build_f5dyn.py" --out "$WORK/xfeat_f5r" --val "$D/val" --test "$D/test" --train "${T[@]}" --randp "$WORK/randp" --horizon --hist-later --seed 0
step f5_next_columns "$PYF" -I "$PYD/f5_next_columns.py" --solution1 "$S1" --work "$WORK"
