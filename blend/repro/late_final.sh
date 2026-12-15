#!/bin/bash
# The second final file, blend_B2_late28_m10.parquet (stage 4 of solution 4): B2 with a smaller share of block 096 in the test feeds of 28-29.09.
#   PY=... OUT=repro_out/level1 bash repro/late_final.sh      (called by repro/level1_finals.sh)
# Inputs: the two submitted files of the archive (team_inputs/, linked by link_inputs.sh only when nothing is rebuilt), else the mixes just built in OUT.
set -euo pipefail
cd "$(dirname "$0")/.."; PYBIN=${PY:-.venv/bin/python}; OUT=${OUT:-repro_out/level1}
B2=team_inputs/cand_m096v_B2_wr58_w40.parquet; WR=team_inputs/cand_r4_mix_hzpol26_top_p15_t10_wr58.parquet; FROM="the submitted B2 and WR"
if [ ! -f "$B2" ] || [ ! -f "$WR" ]; then B2=$OUT/finals/cand_m096v_B2_wr58_w40_twin.parquet; WR=$OUT/wr_without_096.parquet; FROM="B2 and WR built in this run"; fi
DST=$OUT/finals/blend_B2_late28_m10.parquet; [ ! -e "$DST" ] || { echo "refusing: $DST exists"; exit 1; }
"$PYBIN" -I -c "
import sys, numpy as np, polars as pl
t = 'data/compact/test/'
pl.DataFrame({'feed_id': np.load(t + 'feed_id.npy').astype(np.int32), 'ts': np.load(t + 'timestamp.npy').astype(np.int64)}).write_parquet(sys.argv[1])" "$OUT/feeds_test.parquet"
"$PYBIN" -I ../solutions/04_block096/repro_096/4_late_blend.py B2="$B2" WR="$WR" OUT="$DST" BLOCK=team_inputs/submission_096.parquet FEEDS="$OUT/feeds_test.parquet" > "$OUT/late_final.log" 2>&1 \
  || { echo "FAILED late_final"; tail -5 "$OUT/late_final.log"; exit 1; }
M=$(md5sum < "$DST" | cut -d' ' -f1); E=0a0d3fc772e2516803db3cd8014429e6
[ "$M" = "$E" ] && V="the expected file" || V="differs from the expected file ($E); compare with repro/compare_submissions.py"
echo "FINAL late28 $(pwd)/$DST: from $FROM, md5 $M -> $V"
