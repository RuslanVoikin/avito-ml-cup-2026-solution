#!/bin/bash
# Step 1 (CPU): raw data -> compact arrays, random-order feeds of train, the f5 columns of the networks, the features of the blend.
source "$(dirname "$0")/common.sh"
for s in val test train:16; do n=${s/:/}; step "compact_$n" in_work "$PY" -I "$S1/scripts/prepare.py" --data "$AVITO_DATA" --out data/compact --split "$s"; done
for ((k = 0; k < TRAIN_CHUNKS; k++)); do
  step "compact_${CHUNKS[$k]}" in_work "$PY" -I "$S1/scripts/prepare.py" --data "$AVITO_DATA" --out data/compact --split "train:$((k * CHUNK_FILES))-$((k * CHUNK_FILES + CHUNK_FILES - 1))"; done
T=("${CHUNKS[@]/#/data/compact/}"); VT=(--val data/compact/val --test data/compact/test)
step random_order_feeds in_work "$PY" -I "$S1/runs/proposals/r15_randomized_feeds.py" --out runs/randp "${VT[@]}" --train "${T[@]}" --sample 100000
step f5_columns in_work "$PY" -I "$S1/scripts/build_f5dyn.py" --out xfeat_f5r "${VT[@]}" --train "${T[@]}" --randp runs/randp --horizon --hist-later --seed 0
step f5_next_columns "$PY" -I "$PYD/f5_layer.py" columns --solution1 "$S1" --work "$WORK"
# the features that only the blend reads (README.md, 6.3)
R16=(--reference data/compact/train16)
step blend_item_change in_work "$PY" -I "$S1/scripts/build_item_change.py" "${R16[@]}" --features-dir data/features_chg16
step blend_item_views in_work "$PY" -I "$S1/scripts/build_item_views.py" "${R16[@]}" --features-dir data/features_views16
step blend_collab in_work "$PY" -I "$S1/scripts/build_collab.py" --compact data/compact --train-glob train16 --out data/features
step blend_future_pop in_work "$PY" -I "$S1/scripts/build_future_pop.py" --out data/features_fp
step blend_exposure in_work "$PY" -I "$S1/scripts/build_exposure.py" data/features_exposure "${T[@]}" data/compact/val data/compact/test
