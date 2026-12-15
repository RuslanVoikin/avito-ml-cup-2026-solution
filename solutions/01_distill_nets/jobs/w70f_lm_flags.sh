#!/bin/bash
# w70f (24.11 ~17:10 MSK): research_1123 «Дополнение 9», patches/lm/README.md step 1 — LM mask flags (CPU only, next to
# training at nice 10, 16 threads): 4 LightGBM models (candidates / history x test / train) -> bit-packed keep flags per train chunk in
# runs/lm_mask. Gate from the README: the cell table's "mean |difference to the test|" for the LM mask must be <= 0.03, else no LM arm.
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export OMP_NUM_THREADS=16
log() { echo "W70F $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
PY=.venv/bin/python; LM=/workspace/agents/main/lm
[ "$(md5sum < $LM/build_lm_mask.py | cut -c1-8)" = 09922d7b ] || { log "STOP: build_lm_mask.py md5"; exit 1; }
[ -e runs/lm_mask ] && { log "STOP: runs/lm_mask exists"; exit 1; }
TR=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
log "LM flags started (pid $$)"; t0=$(date +%s)
nice -n 10 $PY -I -W ignore $LM/build_lm_mask.py --test data/compact/test --tables runs/multi_clean_tables $TR --threads 16 --out runs/lm_mask > runs/lm_mask.log 2>&1 \
  || { log "STOP: LM flags failed ($(tail -1 runs/lm_mask.log | cut -c1-150))"; exit 1; }
gap=$(grep -o 'LM mask [0-9.]*$' runs/lm_mask.log | tail -1 | awk '{print $3}')
log "LM flags done ($(( ($(date +%s) - t0) / 60 )) min, $(ls runs/lm_mask/*_cand_keep.npy | wc -l) chunks, $(du -sh runs/lm_mask | cut -f1)): $(grep -o 'mean |difference to the test|.*' runs/lm_mask.log | tail -1); gate LM <= 0.03: $(awk -v g="$gap" 'BEGIN { print (g != "" && g <= 0.03) ? "PASS" : "FAIL" }')"
