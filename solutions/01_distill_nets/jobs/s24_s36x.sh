#!/bin/bash
# s36x (2026-11-19 ~01:10 MSK; CPU only, no GPU): after "S36 DONE" export the hold-out ruler cache of nn-401..404
# (runs/agents/main/export_ruler_cache.py, as n81 did for s33-C / s34), then keep the box up (prefix s24_ -> the finalizer waits) until the
# local watcher n85 has pulled the s36 snapshots and the ruler cache and touched runs/S36_PULLED (max 60 min). Markers "S36X ...".
#   copy as jobs/s24_s36x.sh;  setsid -f nohup bash jobs/s24_s36x.sh > runs/s24_s36x.out 2>&1 < /dev/null
cd /workspace/avito || exit 1
log() { echo "S36X $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
log "armed (pid $$): waits for S36 DONE, exports the ruler cache of nn-401..404, holds the box until runs/S36_PULLED (max 60 min)"
until grep -q "^S36 DONE" runs/s19_markers.log; do sleep 60; done
nice -n 19 env OMP_NUM_THREADS=2 .venv/bin/python -I /workspace/agents/main/export_ruler_cache.py nn-401 nn-402 nn-403 nn-404 > runs/s36x_export.log 2>&1 \
  && log "export done ($(tail -1 runs/s36x_export.log | cut -c1-120))" || log "export FAILED ($(tail -2 runs/s36x_export.log | tr '\n' ' ' | cut -c1-200))"
log "ready for pull"
t0=$(date +%s)
until [ -f runs/S36_PULLED ]; do
  [ $(( $(date +%s) - t0 )) -ge 3600 ] && { log "no S36_PULLED within 60 min -> release the box"; break; }
  sleep 30
done
echo "S36X DONE" >> runs/s19_markers.log
