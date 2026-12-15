#!/bin/bash
# Step 5: the blend of the 14 test files with the fitted coefficients (blend_weights.json) ->
#   submission/honestfit-plus-folds5-fvrate.rebuilt.parquet (final, with the future-views correction),
#   submission/honestfit-plus-folds5.rebuilt.parquet (the same blend before that correction) and
#   submission/honestfit-plus-folds.rebuilt.parquet (the file of 2.12 with folds 0, 1, 3, 4: the label-nets input of the team blend)
source "$(dirname "$0")/common.sh"
# The rebuilt files are compared with the sent ones when those are in submission/ (they are not part of this code repository).
S="$SOL/submission"; CHECKS=()
[ -f "$S/honestfit-plus-folds5-fvrate.parquet" ] && CHECKS+=(--check "$S/honestfit-plus-folds5-fvrate.parquet")
[ -f "$S/honestfit-plus-folds5.parquet" ] && CHECKS+=(--check-base "$S/honestfit-plus-folds5.parquet")
[ -f "$S/honestfit-plus-folds.parquet" ] && CHECKS+=(--check-folds4 "$S/honestfit-plus-folds.parquet")
$PY blend.py "${CHECKS[@]}" || exit 1
for f in honestfit-plus-folds5-fvrate honestfit-plus-folds5 honestfit-plus-folds; do
  if [ -f "$S/$f.parquet" ]; then $PY compare_submissions.py "$S/$f.rebuilt.parquet" "$S/$f.parquet" || exit 1
  else echo "$f: no sent file in submission/, comparison skipped"; fi
done
