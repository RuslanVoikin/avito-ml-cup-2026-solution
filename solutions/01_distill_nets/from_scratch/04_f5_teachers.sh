#!/bin/bash
# Step 4 (CPU): the f5 terms on top of teacher 16 (files for the blend) and the teachers with these terms: T15, T15n, T15n_cf.
source "$(dirname "$0")/common.sh"
for part in term_t15 term_t15s term_t15n teacher_t15s teacher_t15n teacher_t15n_cf; do
  step "f5_$part" env CUDA_VISIBLE_DEVICES= "$PY" -I "$PYD/f5_layer.py" "$part" --solution1 "$S1" --work "$WORK" --threads "$THREADS"; done
