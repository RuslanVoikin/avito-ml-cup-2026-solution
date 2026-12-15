#!/bin/bash
# w70r (24.11 ~18:25 MSK): ruler-calibrated LM flags "LMr" on the box CPU (jobs/box/build_lm_ruler_flags.py) -> runs/lm_mask_ruler
# (+ OK when its gate passes), then the LMr ruler cache base /workspace/agents/main/ruler_cache_lmr (export_ruler_cache_lm.py with LM_* env).
# Why: research's LM flags hide too much on the randomized held-out ruler feeds (per-feed coverage 0.320 vs the test's 0.357; T-masked 0.360).
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export OMP_NUM_THREADS=16
log() { echo "W70R $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
PY=.venv/bin/python; LM=/workspace/agents/main/lm
[ -e runs/lm_mask_ruler ] && { log "STOP: runs/lm_mask_ruler exists"; exit 1; }
grep -Eq "^W70F [0-9]{2}:[0-9]{2} LM flags done .*PASS" runs/s19_markers.log || { log "STOP: research's LM flags not done"; exit 1; }
[ "$(md5sum < $LM/build_lm_mask.py | cut -c1-8)" = 09922d7b ] || { log "STOP: build_lm_mask.py md5"; exit 1; }
TR=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
log "LMr flags started (pid $$)"; t0=$(date +%s)
nice -n 10 $PY -I -W ignore $LM/build_lm_ruler_flags.py --test data/compact/test --tables runs/multi_clean_tables --models runs/lm_mask \
    --pack /workspace/agents/ho_ruler_1116/pack --out runs/lm_mask_ruler $TR > runs/lm_mask_ruler.log 2>&1 \
  || { log "STOP: LMr flags failed ($(tail -1 runs/lm_mask_ruler.log | cut -c1-150))"; exit 1; }
log "LMr flags done ($(( ($(date +%s) - t0) / 60 )) min): $(grep -o 'gate .*' runs/lm_mask_ruler.log | tail -1 | cut -c1-200)"
[ -f runs/lm_mask_ruler/OK ] || exit 0
LM_FLAGS=/workspace/avito/runs/lm_mask_ruler LM_OUT=/workspace/agents/main/ruler_cache_lmr LM_SUFFIX=-holmr nice -n 10 $PY -I $LM/export_ruler_cache_lm.py \
    > runs/lm_mask_ruler_base.log 2>&1 && log "LMr ruler base: $(grep -o 'coverage .*' runs/lm_mask_ruler_base.log | cut -c1-160)" \
  || log "LMr ruler base FAILED ($(tail -1 runs/lm_mask_ruler_base.log | cut -c1-150))"
