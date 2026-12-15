#!/bin/bash
# Small-audience view (2026-11-13): audience vectors for the items with 1-4 history events (the min-count-5 audience covers
# 40.8 % of val candidates, >= 1 event 62.0 %; val AUC of cos(user, audience) 0.58-0.60 for 1-4 users vs 0.61 for >= 5).
# Model: build_audience.py --min-count 1 --max-count 4 --count-col (128-d unit mean + log1p(n) / 7); tables for CANDIDATES
# only (CAND_ONLY=1: a history item's only user is often the feed's own user). Read next to the multi tables:
#   --i2v-dir runs/multi_tables,runs/aud_small_tables   (i2v_dim 192 + 129)
# --drop-shown: the train leak check (2026-11-13) found small audiences inflated on TRAIN feeds (val AUC 0.58-0.60 vs train
# 0.65-0.66 for 1-4 users: a user's later history holds their own contacts) -> drop every event of a user on an item that
# was a candidate in any of that user's feeds. --cand-vocab: only items that are a candidate somewhere (the view is
# candidate-only). After the model: AUC of cos(user, small audience) on val vs the last train chunk (leak gone = similar).
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export OMP_NUM_THREADS=2
SPLITS=$(ls -d data/compact/train_*_* | tr '\n' ' ')" data/compact/val data/compact/test"
ARGS=$(for d in $SPLITS; do printf -- "--split %s " "$d"; done)
run() { nice -n 10 .venv/bin/python -I "$@"; }
echo "AUDSMALL started" >> runs/s19_markers.log
[ -f runs/aud_small_model/vectors.npy ] || run scripts/build_audience.py $ARGS --out runs/aud_small_model --min-count 1 --max-count 4 --count-col --drop-shown --cand-vocab > runs/aud_small_model.log 2>&1
for sp in val train_448_511; do run scripts/audience_horizon_check.py data/compact/$sp runs/aud_small_model > runs/aud_small_leak_$sp.txt 2>&1 & done
mkdir -p runs/aud_small_tables runs/aud_small_logs
for d in $SPLITS; do
  CAND_ONLY=1 run scripts/build_i2v_tables.py runs/aud_small_model runs/aud_small_tables "$d" > "runs/aud_small_logs/$(basename "$d").log" 2>&1 &
done
wait
n=$(ls runs/aud_small_tables/*_i2v.npz 2>/dev/null | wc -l)
echo "AUDSMALL_DONE tables=$n $(grep -h '^val' runs/aud_small_logs/val.log | head -1)" >> runs/s19_markers.log
