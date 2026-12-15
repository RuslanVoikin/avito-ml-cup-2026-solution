#!/bin/bash
# CPU night job #4 (2026-11-18 ~20:35 MSK): FAIR val proxy for the i2v variant B. A / B used corpora with TEST histories,
# which lie 2-7 days AFTER val, so val rows got coverage from future interactions that test rows (0-4 days of future inside the test
# period) cannot have. B_fair = train + val histories x5, NO test split, features for val only. Also A_fair = train + val, no repeat.
# 12 workers each, sequential, nice 19. Prefix s24_. Markers "CPUI2V4 ..." / "CPUI2V4 DONE".
cd /workspace/avito || exit 1
log() { echo "CPUI2V4 $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
SC=/workspace/agents/main/build_item2vec_recent.py; OUT=/workspace/agents/main/i2v_recent
TR=$(for d in $(ls -d data/compact/train_*_*); do printf -- "--split %s " "$d"; done)
log "armed (pid $$)"
for v in Afair Bfair; do
  case $v in Afair) X="" ;; Bfair) X="--recent-repeat 5" ;; esac
  rm -rf /dev/shm/i2v_$v; log "$v start ($X)"
  nice -n 19 env OMP_NUM_THREADS=2 .venv/bin/python -I $SC $TR --split data/compact/val --score data/compact/val --drop-shown --no-vectors \
    --workers 12 $X --out /dev/shm/i2v_$v > runs/cpu_i2v_$v.log 2>&1 \
    && mkdir -p $OUT/$v && cp /dev/shm/i2v_$v/*_i2v.parquet $OUT/$v/ && log "$v done ($(tail -1 runs/cpu_i2v_$v.log | cut -c1-110))" \
    || log "$v FAILED ($(tail -2 runs/cpu_i2v_$v.log | tr '\n' ' ' | cut -c1-200))"
  rm -rf /dev/shm/i2v_$v
done
echo "CPUI2V4 DONE" >> runs/s19_markers.log
