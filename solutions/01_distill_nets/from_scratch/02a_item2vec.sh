#!/bin/bash
# Option (CPU): train the item2vec model on the histories of train, val and test instead of taking the stored one. After step 1, before step 2.
# 64 numbers per item, window 5, 3 epochs, items seen at least 5 times. Training in many threads is not deterministic: the vectors differ from run to run.
I2V_MODEL=rebuild; source "$(dirname "$0")/common.sh"
i2v_folder
step item2vec in_work "$PY" -I "$S1/scripts/build_item2vec.py" $(each --split "${CHUNKS[@]}" val test) --workers "$THREADS" --out runs/i2v_model
step item2vec_check "$PY" -I "$PYD/check_item2vec.py" "$WORK/runs/i2v_model" "${PART1:-none}/runs/i2v_model"
[ "${DRY_RUN:-0}" = 1 ] || cat "$WORK/logs/item2vec_check.log"
