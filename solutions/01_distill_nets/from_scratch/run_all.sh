#!/bin/bash
# Solution 1 from the raw data: environment -> features -> vector tables -> teacher 16 -> f5 teachers -> 24 networks -> 36 polishes -> trees -> files for the blend.
#   PART1_DIR=/data/avito_archive AVITO_DATA=/data/competition AVITO_WORK=/data/avito-distill bash run_all.sh      (about 5-7 days on one RTX 4090)
#   TRIAL=1 ... bash run_all.sh        a check of every step on an eighth of train, results in $AVITO_WORK-trial
# Finished steps are skipped, so the script can be started again after an interruption.
D="$(cd "$(dirname "$0")" && pwd)"
for s in 00_env 01_data 02_tables 03_teacher16 04_f5_teachers 05_nets 06_polish 07_trees 08_export; do echo "== $s"; bash "$D/$s.sh" || { echo "STOPPED at $s"; exit 1; }; done
echo SOLUTION1_DONE
