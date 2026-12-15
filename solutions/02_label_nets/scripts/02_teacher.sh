#!/bin/bash
# Step 2: the teacher teacherL8 = mean logit of 8 seeds of the ES6 recipe on every train-L row.
# Writes $AVITO_CACHE/nn-v1/train-L/teacherL8.npy, read by every student and fold model (--teacher teacherL8).
#
#   bash scripts/02_teacher.sh weights   # build it from the shipped weights of the 8 seeds (weights-teacher/), ~45 min on a GPU
#   bash scripts/02_teacher.sh train     # train the 8 seeds from scratch first (trunk + branch each), ~19 h on one RTX 4070 Ti SUPER
#
# In both modes every seed scores all train-L rows (teacher.py score) and the scores are averaged (teacher.py mean).
source "$(dirname "$0")/common.sh"
MODE="${1:-${TEACHER:-}}"
[ "$MODE" = weights ] || [ "$MODE" = train ] || { echo "usage: $0 weights|train   (or TEACHER=weights|train)"; exit 1; }
[ "$MODE" = train ] || [ "${DRY_RUN:-0}" = 1 ] || [ -d "$SOL/weights-teacher" ] || { echo "missing: $SOL/weights-teacher (the weights are not part of this code repository, see README.md)"; exit 1; }
SEEDS="1 2 4 3 6 5 8 7"      # this order is the order of the sum in the original teacher (float rounding)
if [ "$MODE" = weights ]; then
  for s in $SEEDS; do
    n=es6-s$s-b8
    [ "${DRY_RUN:-0}" = 1 ] && { echo "copy-$n :: cp weights-teacher/$n/* runs/$n/"; continue; }
    mkdir -p runs/$n; for f in "$SOL"/weights-teacher/$n/*; do [ -f runs/$n/$(basename "$f") ] || cp "$f" runs/$n/; done
  done
else
  for s in $SEEDS; do train_model es6-s$s "$ES6" $s; done
fi
for s in $SEEDS; do [ -f runs/es6-s$s-b8/train-scores.npy ] || step es6-s$s-score $PY teacher.py score es6-s$s-b8; done
step teacher $PY teacher.py mean --size L --z off --half --name teacherL8 $(for s in $SEEDS; do printf "es6-s%s-b8 " $s; done)
echo TEACHER_DONE
