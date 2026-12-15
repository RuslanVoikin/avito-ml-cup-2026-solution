#!/bin/bash
# Item-vector research checks (2026-11-13, CPU only, lowest CPU / IO priority next to the GPU jobs):
#   1-2) audience vectors below min-count 5: val coverage and AUC per audience size, full corpus and train-only corpus
#   3)   weekday vs weekend strength of the vector views against the two-tower score on train (public = weekend)
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
TRAIN=$(ls -d data/compact/train_*_* | tr '\n' ' ')
run() { nice -n 19 ionice -c3 .venv/bin/python -I "$@"; }
echo "VECCHECKS started" >> runs/s19_markers.log
run scripts/audience_coverage_check.py data/compact/val full $TRAIN data/compact/val data/compact/test > runs/aud_coverage_full.txt 2>&1 &
run scripts/audience_coverage_check.py data/compact/val past $TRAIN > runs/aud_coverage_past.txt 2>&1 &
run scripts/vector_weekday_check.py runs/aud_model runs/i2v_model data/compact/train_000_063 data/compact/train_256_319 > runs/vec_weekday.txt 2>&1 &
wait
echo "VECCHECKS_DONE" >> runs/s19_markers.log
