#!/bin/bash
# Step 8: $WORK/for_blend, the folder layout that blend/link_inputs.sh reads (DISTILL_RUNS=$WORK/for_blend).
source "$(dirname "$0")/common.sh"
step export "$PY" -I "$PYD/export_for_blend.py" --run-json "$RJ" --work "$WORK"
if [ -n "$PART1" ]; then step compare_with_archive "$PY" -I "$PYD/compare_with_archive.py" --work "$WORK" --part1 "$PART1"; [ "${DRY_RUN:-0}" = 1 ] || cat "$WORK/logs/compare_with_archive.log"; fi
