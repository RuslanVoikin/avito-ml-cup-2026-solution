#!/bin/bash
# Solution 3 from the raw data: environments -> f5 columns -> features -> 4 teachers -> 8 students -> polish -> predictions for the blend.
#   AVITO_DATA=/data/competition AVITO_WORK=/data/avito-hivaze bash scripts/run_all.sh        (more than a day on one card)
#   TRIAL=1 ... bash scripts/run_all.sh        a check of every step on a quarter of train, results in $AVITO_WORK-trial
# Finished steps are skipped, so the script can be started again after an interruption.
D="$(cd "$(dirname "$0")" && pwd)"
for s in 00_env 01_f5_columns 02_features 03_teachers 04_students 05_polish 06_export; do echo "== $s"; bash "$D/$s.sh" || { echo "STOPPED at $s"; exit 1; }; done
echo SOLUTION3_DONE
