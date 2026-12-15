#!/bin/bash
# Step 5 (GPU): the polish of the 8 students: 2 more epochs without dropout, step size 1e-4 -> 1e-5 (third_party/hivaze_polish/README.md).
#   bash scripts/05_polish.sh [MEMBER ...]        (default: all 8)
source "$(dirname "$0")/common.sh"
P="$S3/third_party/hivaze_polish"
polish() {
  local m=$1 more=(); [ "$TRIAL" = 1 ] && more=(--trial-steps "$TRIAL_STEPS")
  drop_member "${m}_pol"
  on_gpu "$PYH" -I "$P/hz_stale_polish_member.py" --member "$m" --device cuda:0 --polish-driver "$P/hz_polish_member.py" \
    --stale-dose 0 --epochs 2 --lr 1e-4 --lr-end 1e-5 --micro 1 $(host_table_flag) ${more[@]+"${more[@]}"}; }
for m in ${@:-$STUDENTS}; do step "polish_$m" polish "$m"; done
