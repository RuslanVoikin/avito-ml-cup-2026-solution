#!/bin/bash
# Step 4 (GPU): 8 distilled students (seeds 961, 962; full / popularity-light view; without / with our f5 columns), 10 epochs each.
#   bash scripts/04_students.sh [MEMBER ...]      (default: all 8; with two cards start it twice with different GPU= and members)
source "$(dirname "$0")/common.sh"; source "$(dirname "$0")/train_member.sh"
for m in ${@:-$STUDENTS}; do train_member "$m"; done
