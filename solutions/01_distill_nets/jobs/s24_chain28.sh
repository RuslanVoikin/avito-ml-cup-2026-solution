#!/bin/bash
# Chain on the box (2026-11-16 ~16:50 MSK): after s27 ends (marker "CHAIN27 DONE"), rescore
# students on VAL with the creation-date valmask (scripts/score_vmask.py --days 7: behavioural vectors of candidate items created in
# the 7 d before the train cutoff hidden = test's frozen-table regime, with labels). Val only, snapshot mean (6 states) like the
# stored val_scores_snap. Exactness check: nn-252 with --days 0 must reproduce runs/nn-252/val_scores_snap.npy. Two GPU queues.
# Prefix s24_ keeps the local finalizer from stopping the box in between. Markers "CHAIN28".
#   setsid nohup bash jobs/s24_chain28.sh > runs/s24_chain28.out 2>&1 < /dev/null &
cd /workspace/avito || exit 1
source scripts/remote_env.sh
log() { echo "CHAIN28 $*" >> runs/s19_markers.log; }
WAIT_UNTIL=$(date -d "2026-11-17 05:00 UTC" +%s)
log "armed (pid $$); waiting for CHAIN27 DONE"
until grep -q "^CHAIN27 DONE" runs/s19_markers.log; do
  [ "$(date +%s)" -ge "$WAIT_UNTIL" ] && { log "STOP: s27 not over by WAIT_UNTIL -> no valmask scoring"; exit 1; }
  sleep 60
done
until ! pgrep -f "[s]cripts/(train|rescore)_nn.py" > /dev/null; do sleep 60; done
[ -f scripts/score_vmask.py ] || { log "STOP: scripts/score_vmask.py missing"; exit 1; }
score() { gpu=$1; run=$2; days=$3; out=runs/$run-vmask$days
  [ -d "runs/$run" ] && [ -f "runs/$run/snap_states.pt" ] || { log "skip $run (no run dir / snap states)"; return; }
  [ -e "$out" ] && return
  CUDA_VISIBLE_DEVICES=$gpu timeout 3600 .venv/bin/python -I scripts/score_vmask.py --days "$days" -- --run "runs/$run" --out "$out" --skip-test --snap-states 6 > "$out.log" 2>&1 \
    && log "$run vmask$days: $(grep -o 'val fp32 [0-9.]*' "$out.log" | head -1) | $(grep -o 'hidden.*' "$out.log" | head -1 | cut -c1-80)" \
    || log "FAILED $run vmask$days ($out.log)"; }
log "start: exactness check + 17 students"
( score 0 nn-252 0; for r in nn-184 nn-194 nn-232 nn-234 nn-252 nn-271 nn-273 nn-291 nn-293; do score 0 $r 7; done ) &
( for r in nn-192 nn-231 nn-233 nn-254 nn-272 nn-274 nn-292 nn-294; do score 1 $r 7; done ) &
wait
.venv/bin/python -I -c "
import numpy as np
a = np.load('runs/nn-252-vmask0/val_scores.npy').astype(np.float64); b = np.load('runs/nn-252/val_scores_snap.npy').astype(np.float64)
print(f'exactness: max |vmask0 - stored snap| = {np.abs(a - b).max():.2e}')" >> runs/s24_chain28.out 2>&1
log "exactness: $(tail -1 runs/s24_chain28.out)"
log DONE
