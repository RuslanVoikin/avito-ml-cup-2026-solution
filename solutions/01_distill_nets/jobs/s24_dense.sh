#!/bin/bash
# Post-night diagnostic (2026-11-15, written before any night val exists): re-score the f5 students of
# jobs/s24_night.sh MODE=f5stop (nn-252, nn-254) on VAL with DENSE-future f5 inputs (/workspace/avito/xfeat_f5r_denseval:
# universe = val + test, later share 0.266 ≈ public 0.24 vs plain val 0.108), snapshot-averaged like val_scores_snap.npy.
# Local read-out: runs/proposals/night_f5_readout.py --dense (base students get the dense post-hoc rule term).
# Waits for "NIGHT DONE" (exits on NIGHT STOP / FAILED or at WAIT_UNTIL). Prefix s24_ keeps the finalizer from stopping the box.
#   setsid nohup bash jobs/s24_dense.sh > runs/s24_dense.out 2>&1 < /dev/null &
cd /workspace/avito || exit 1
source scripts/remote_env.sh
log() { echo "NIGHT-DENSE $*" >> runs/s19_markers.log; }
WAIT_UNTIL=$(date -d "${WAIT_UNTIL:-2026-11-16 08:00 UTC}" +%s)
DENSE=/workspace/avito/xfeat_f5r_denseval
grep -q "xfeat-dir" <(.venv/bin/python -I scripts/rescore_nn.py --help) || { log "STOP: rescore_nn.py has no --xfeat-dir"; exit 1; }
log "armed; waiting for NIGHT DONE"
until grep -qE "^NIGHT (DONE|STOP|FAILED)" runs/s19_markers.log; do
  [ "$(date +%s)" -ge "$WAIT_UNTIL" ] && { log "STOP: no NIGHT DONE by WAIT_UNTIL"; exit 1; }
  sleep 60
done
grep -q "^NIGHT DONE" runs/s19_markers.log || { log "night did not finish normally -> skip"; exit 0; }
for r in nn-252 nn-254; do
  [ -f runs/$r/snap_states.pt ] || { log "$r: no snap_states.pt -> skip"; continue; }
  XD=$(python3 -c "import json; print(json.load(open('runs/$r/run.json')).get('xfeat_dir') or '')")
  case "$XD" in
    /workspace/avito/xfeat_f5r) DD=$DENSE ;;
    /dev/shm/night_xf)  # nbrx (2 columns) + f5 (15): rebuild the same layout with the dense f5 val columns
      DD=/dev/shm/night_xf_dense; mkdir -p $DD
      [ -f $DD/val_x.npy ] || .venv/bin/python -I -c "import numpy as np; a = np.load('/dev/shm/cold/nbrx/val_x.npy'); b = np.load('$DENSE/val_x.npy'); np.save('$DD/val_x.npy', np.concatenate([a.astype(np.float16), b.astype(np.float16)], 1))" ;;
    *) log "$r: unexpected xfeat_dir '$XD' -> skip"; continue ;;
  esac
  rm -rf runs/$r-dense
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/rescore_nn.py --run runs/$r --skip-test --snap-states 6 --xfeat-dir $DD --out runs/$r-dense > runs/$r-dense.log 2>&1 \
    && log "$r dense re-score done" || log "$r dense re-score FAILED (runs/$r-dense.log)"
done
log DONE
