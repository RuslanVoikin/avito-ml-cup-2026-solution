#!/bin/bash
# Step 6: the 16 predictions as parquet files in the folders the team blend reads -> $WORK/predictions/hz_*/ .
source "$(dirname "$0")/common.sh"
step export env -C "${HZ:-/}" "$PYH" -I "$PYD/export_predictions.py" --out "$OUT"
[ "${DRY_RUN:-0}" = 1 ] && exit 0
echo "predictions: $OUT"
if [ "$TRIAL" = 1 ]; then echo "TRIAL: these models are not trained, do not submit their blend"
else echo "blend: HIVAZE_RUNS=$OUT bash blend/link_inputs.sh PART1_DIR   (from the repository root), then make blend"; fi
