#!/bin/bash
# s37x v2 (2026-11-19 ~13:10 MSK) — replaces the waiting s37x v1. Fix: the running s37 rescoring block was copied from s36 and
# rescoring nn-401..404 (already done), so nn-411..414 get no -ho scores (found by the research_1119 session). This job, after "S37 DONE"
# and once no train / rescore process runs: rescoring nn-411..414 on the held-out randomized train feeds (exactly s37's score() for the
# right runs, two per GPU), exports their ruler cache, then keeps the box up (prefix s24_) until n88 has pulled everything and touched
# runs/S37_PULLED (max 60 min). Markers "S37X ...", ends with "S37X DONE".
#   copy as jobs/s24_s37x.sh;  setsid -f nohup bash jobs/s24_s37x.sh > runs/s24_s37x.out 2>&1 < /dev/null
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "S37X $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
log "armed v2 (pid $$): after S37 DONE rescoring nn-411..414 (-ho), export the ruler cache, hold until runs/S37_PULLED (max 60 min)"
until grep -q "^S37 DONE" runs/s19_markers.log; do sleep 60; done
until ! pgrep -f "[s]cripts/(train|rescore)_nn.py" > /dev/null; do sleep 60; done
TRAIN=$(ls -d data/compact/train_*_* | tr '\n' ' '); SPL=$(for d in $TRAIN; do printf -- "--score-split %s " "$d"; done)
score() { gpu=$1; r=$2
  [ -e runs/$r-ho ] || CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -I scripts/rescore_nn.py --run runs/$r --snap-states 6 --skip-test --heldout-randp runs/randp $SPL --out runs/$r-ho > runs/$r-ho.log 2>&1; }
score 0 nn-411 & score 1 nn-412 & wait
score 0 nn-413 & score 1 nn-414 & wait
ok=1; for r in nn-411 nn-412 nn-413 nn-414; do [ -d runs/$r-ho ] || { ok=0; log "rescoring $r FAILED ($(tail -1 runs/$r-ho.log 2>/dev/null | cut -c1-120))"; }; done
log "rescoring done (ok=$ok); free $(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9) GB"
nice -n 19 env OMP_NUM_THREADS=2 .venv/bin/python -I /workspace/agents/main/export_ruler_cache.py nn-411 nn-412 nn-413 nn-414 > runs/s37x_export.log 2>&1 \
  && log "export done ($(tail -1 runs/s37x_export.log | cut -c1-120))" || log "export FAILED ($(tail -2 runs/s37x_export.log | tr '\n' ' ' | cut -c1-200))"
log "ready for pull"
t0=$(date +%s)
until [ -f runs/S37_PULLED ]; do
  [ $(( $(date +%s) - t0 )) -ge 3600 ] && { log "no S37_PULLED within 60 min -> release the box"; break; }
  sleep 30
done
echo "S37X DONE" >> runs/s19_markers.log
