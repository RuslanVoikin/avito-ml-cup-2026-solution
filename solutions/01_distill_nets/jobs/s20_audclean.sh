#!/bin/bash
# Clean audience view for gen-16 (prepared 2026-11-13, NOT launched): the min-5 audience inside runs/multi_tables is
# inflated on TRAIN feeds by the users' own later contacts (train − val within-feed AUC +0.036 for 5-9 users, +0.009 for
# 10-49 before the fix; with --drop-shown train is below val in every bucket and val loses only 0.001). Builds the same
# view (128-d unit mean, min count 5) from the drop-shown corpus, tables for candidates AND history (same columns for both
# sides, like multi_tables), to be read next to the item2vec tables:
#   --i2v-dir runs/i2v_tables,runs/aud5_clean_tables[,runs/aud_small_tables]
# Needs ~46 GB (model 7 GB + tables ~39 GB): refuses to start below 50 GB free. Frees nothing by itself.
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export OMP_NUM_THREADS=2
free_gb=$(df -BG --output=avail /workspace | tail -1 | tr -dc '0-9')
if [ "${free_gb:-0}" -lt 50 ]; then echo "AUDCLEAN refused: only ${free_gb} GB free (needs 50)" >> runs/s19_markers.log; exit 1; fi
SPLITS=$(ls -d data/compact/train_*_* | tr '\n' ' ')" data/compact/val data/compact/test"
ARGS=$(for d in $SPLITS; do printf -- "--split %s " "$d"; done)
run() { nice -n 10 .venv/bin/python -I "$@"; }
echo "AUDCLEAN started (${free_gb} GB free)" >> runs/s19_markers.log
[ -f runs/aud5_clean_model/vectors.npy ] || run scripts/build_audience.py $ARGS --out runs/aud5_clean_model --drop-shown > runs/aud5_clean_model.log 2>&1
mkdir -p runs/aud5_clean_tables runs/aud5_clean_logs
for d in $SPLITS; do
  run scripts/build_i2v_tables.py runs/aud5_clean_model runs/aud5_clean_tables "$d" > "runs/aud5_clean_logs/$(basename "$d").log" 2>&1 &
done
wait
n=$(ls runs/aud5_clean_tables/*_i2v.npz 2>/dev/null | wc -l)
echo "AUDCLEAN_DONE tables=$n $(grep -h '^val' runs/aud5_clean_logs/val.log | head -1)" >> runs/s19_markers.log
