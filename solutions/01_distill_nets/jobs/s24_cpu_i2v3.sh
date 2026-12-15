#!/bin/bash
# CPU night job #3 (2026-11-18 ~20:33 MSK): i2v variant BC = fresh train corpus (feeds from 09-16 MSK, as C) + val / test
# histories x5 (as B): C's fresher vectors where covered (+10e-4 on contact-covered feeds, t 4.1) with B's coverage of test-period items.
# Starts once no train / rescore process runs (s34 v2 done); 16 workers, nice 19. Prefix s24_. Markers "CPUI2V3 ..." / "CPUI2V3 DONE".
cd /workspace/avito || exit 1
log() { echo "CPUI2V3 $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
SC=/workspace/agents/main/build_item2vec_recent.py; OUT=/workspace/agents/main/i2v_recent
TR=$(for d in $(ls -d data/compact/train_*_*); do printf -- "--split %s " "$d"; done)
log "armed (pid $$)"
until ! pgrep -f "[s]cripts/(train|rescore)_nn.py" > /dev/null; do sleep 60; done
rm -rf /dev/shm/i2v_BC; log "BC start"
nice -n 19 env OMP_NUM_THREADS=2 .venv/bin/python -I $SC $TR --split data/compact/val --split data/compact/test --score data/compact/val --score data/compact/test \
  --drop-shown --no-vectors --workers 16 --recent-repeat 5 --train-min-ts 1789506000 --out /dev/shm/i2v_BC > runs/cpu_i2v_BC.log 2>&1 \
  && mkdir -p $OUT/BC && cp /dev/shm/i2v_BC/*_i2v.parquet $OUT/BC/ && log "BC done ($(tail -1 runs/cpu_i2v_BC.log | cut -c1-110))" \
  || log "BC FAILED ($(tail -2 runs/cpu_i2v_BC.log | tr '\n' ' ' | cut -c1-200))"
rm -rf /dev/shm/i2v_BC
echo "CPUI2V3 DONE" >> runs/s19_markers.log
