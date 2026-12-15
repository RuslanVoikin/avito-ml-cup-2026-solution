#!/bin/bash
# Audience-vector horizon check (2026-11-13, CPU only, lowest CPU / IO priority next to the GPU jobs): the multi-vector
# student nn-184 (item2vec + audience) leads its pair by ~+0.001 on val, but the full-corpus audience vectors also use the
# test-period histories, i.e. up to ~7 days after a val feed (test candidates: 0-3 days). Builds two more audience models
# (train only; train + val) and compares the within-feed AUC of cos(user, audience) on val candidates covered by all three.
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--split %s " "$d"; done)
echo "AUDHORIZON started" >> runs/s19_markers.log
run() { nice -n 19 ionice -c3 .venv/bin/python -I "$@"; }
[ -f runs/aud_model_past/vectors.npy ] || run scripts/build_audience.py $TRAIN --out runs/aud_model_past > runs/aud_model_past.log 2>&1
[ -f runs/aud_model_trval/vectors.npy ] || run scripts/build_audience.py $TRAIN --split data/compact/val --out runs/aud_model_trval > runs/aud_model_trval.log 2>&1
run scripts/audience_horizon_check.py data/compact/val runs/aud_model runs/aud_model_trval runs/aud_model_past > runs/aud_horizon.txt 2>&1
echo "AUDHORIZON_DONE $(tail -3 runs/aud_horizon.txt | tr '\n' ' ')" >> runs/s19_markers.log
