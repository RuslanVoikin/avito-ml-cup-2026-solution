#!/bin/bash
# Links the inputs of the team blend into blend/ (symbolic links, nothing is copied):
#   - predictions and features of solution 1, predictions of solution 3: stored (PART1_DIR, the extracted avito_archive_predictions.zip) or rebuilt;
#   - the test file of each of the other blocks: label nets (solution 2), block 096 (solution 4).
#
#   bash blend/link_inputs.sh PART1_DIR [LABEL_NETS_FILE] [BLOCK096_FILE]
#   AVITO_DATA=DIR DISTILL_RUNS=DIR HIVAZE_RUNS=DIR bash blend/link_inputs.sh "" [LABEL_NETS_FILE] [BLOCK096_FILE]
#
# With an empty PART1_DIR nothing is taken from the archive: all four solutions must be rebuilt, AVITO_DATA (the data of the organisers) gives
# sample_submission.parquet, and the default block files are the rebuilt ones of solutions 2 and 4 in this repository.
# LABEL_NETS_FILE  default: the sent file PART1_DIR/team_inputs/honestfit-plus-folds.parquet. A file rebuilt by solution 2
#                  (solutions/02_label_nets/submission/honestfit-plus-folds.rebuilt.parquet) is used only when given here: it is close to
#                  the sent one but not bit-exact, so the md5 of the finals then differ (compare with blend/repro/compare_submissions.py).
# BLOCK096_FILE    default: the sent file PART1_DIR/team_inputs/submission_096.parquet; a rebuilt block is
#                  solutions/04_block096/runs/block_096/block_096_test.parquet (also not bit-exact).
# An empty argument ("") means the default.
# HIVAZE_RUNS=DIR  (environment) the 16 predictions of solution 3 rebuilt by solutions/03_hivaze_students/scripts/run_all.sh
#                  ($AVITO_WORK/predictions) instead of the stored ones of the archive; the md5 of the finals then differ.
# DISTILL_RUNS=DIR (environment) the predictions and features of solution 1 rebuilt by solutions/01_distill_nets/from_scratch/run_all.sh
#                  ($AVITO_WORK/for_blend) instead of the stored ones; the md5 of the finals then differ as well.
set -eu
B="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(dirname "$B")"
[ $# -ge 1 ] || { echo 'usage: link_inputs.sh PART1_DIR [LABEL_NETS_FILE] [BLOCK096_FILE]   (PART1_DIR "" = without the archive)'; exit 1; }
P1=""; [ -z "$1" ] || P1="$(cd "$1" && pwd)"
LN2="$ROOT/solutions/02_label_nets/submission"
if [ -n "$P1" ]; then
  LAB="${2:-$P1/team_inputs/honestfit-plus-folds.parquet}"; B096="${3:-$P1/team_inputs/submission_096.parquet}"; SAMPLE="$P1/sample_submission.parquet"
else
  LAB="${2:-$LN2/honestfit-plus-folds.rebuilt.parquet}"; B096="${3:-$ROOT/solutions/04_block096/runs/block_096/block_096_test.parquet}"
  for v in AVITO_DATA DISTILL_RUNS HIVAZE_RUNS; do [ -n "${!v:-}" ] || { echo "without the archive of part 1 set $v"; exit 1; }; done
  SAMPLE="$(cd "$AVITO_DATA" && pwd)/sample_submission.parquet"
fi
for f in "$LAB" "$B096" "$SAMPLE"; do [ -f "$f" ] || { echo "missing: $f"; exit 1; }; done

link() {  # link SOURCE TARGET: a symbolic link, refuses to replace a real file or folder
  local src=$1 dst=$2
  [ -e "$src" ] || { echo "missing: $src"; exit 1; }
  if [ -e "$dst" ] && [ ! -L "$dst" ]; then echo "refusing: $dst exists and is not a link"; exit 1; fi
  mkdir -p "$(dirname "$dst")"; ln -sfn "$src" "$dst"; echo "  $dst -> $src"
}

OLD="runs/blend-45-b-multi-hyb20-x-base runs/blend-45-b-multi-hyb20-x-dyn"     # two older blends, only for an extra check inside make_c9t15.py; not needed
if [ -n "$P1" ]; then
echo "solution 1 (stored predictions and features): $P1"
for d in data/compact data/features data/features_chg16 data/features_exposure data/features_fp data/features_views16 \
         runs/remote runs/hz_stage1 runs/hz_stage1b runs/hz_h3 runs/hz_h4 runs/hz_hstale runs/hz_hlight \
         runs/proposals/d15t/out; do
  link "$P1/$d" "$B/$d"
done
fi
for d in $OLD; do      # only where the archive has them; links of an earlier run are removed
  if [ -n "$P1" ] && [ -d "$P1/$d" ]; then link "$P1/$d" "$B/$d"; elif [ -L "$B/$d" ]; then rm "$B/$d"; fi; done
if [ -n "${DISTILL_RUNS:-}" ]; then
  R1="$(cd "$DISTILL_RUNS" && pwd)"; echo "solution 1 (rebuilt predictions and features): $R1"
  for d in data/compact data/features data/features_chg16 data/features_exposure data/features_fp data/features_views16 \
           runs/remote runs/proposals/d15t/out; do link "$R1/$d" "$B/$d"; done
fi
if [ -n "${HIVAZE_RUNS:-}" ]; then
  echo "solution 3 (rebuilt predictions): $HIVAZE_RUNS"
  for d in hz_stage1 hz_stage1b hz_h3 hz_h4 hz_hstale hz_hlight; do link "$(cd "$HIVAZE_RUNS" && pwd)/$d" "$B/runs/$d"; done
fi
link "$SAMPLE" "$B/sample_submission.parquet"
echo "blocks of the other solutions:"
link "$(cd "$(dirname "$LAB")" && pwd)/$(basename "$LAB")" "$B/team_inputs/honestfit-plus-folds.parquet"
link "$(cd "$(dirname "$B096")" && pwd)/$(basename "$B096")" "$B/team_inputs/submission_096.parquet"
# the submitted B2 and WR, inputs of the second final (repro/late_final.sh): only when every block is the stored one
for f in cand_m096v_B2_wr58_w40.parquet cand_r4_mix_hzpol26_top_p15_t10_wr58.parquet; do
  if [ -n "$P1" ] && [ -z "${2:-}${3:-}${DISTILL_RUNS:-}${HIVAZE_RUNS:-}" ] && [ -f "$P1/team_inputs/$f" ]; then link "$P1/team_inputs/$f" "$B/team_inputs/$f"
  elif [ -L "$B/team_inputs/$f" ]; then rm "$B/team_inputs/$f"; fi; done
echo "md5 of the block files (expected: label nets 7547e2446a6d4bbeef190fbf115a802d, block 096 e0f23adc570e99703eb4e8722ff71f9a):"
md5sum "$B/team_inputs/honestfit-plus-folds.parquet" "$B/team_inputs/submission_096.parquet"
[ -n "$P1" ] && [ -z "${2:-}" ] && [ -f "$LN2/honestfit-plus-folds.rebuilt.parquet" ] && \
  echo "note: $LN2/honestfit-plus-folds.rebuilt.parquet exists; to blend it instead of the sent file pass it as the second argument"
exit 0
