#!/bin/bash
# CPU night job #5 (2026-11-18 ~23:25 MSK): FAIR val proxy for the i2v variant B2 (--min-count 2).
# Unfair B2 (corpus with TEST histories, 2-7 days after val): B2 - A +7.16e-4 (lr t +2.89), all of it on feeds whose contact item is
# newly covered (+37e-4, 2719 feeds) -> may be future coverage. B2fair = train + val histories, --min-count 2, NO test split, val features
# only; compare with Afair. 16 workers, nice 19. Prefix s24_. Markers "CPUI2V5 ..." / "CPUI2V5 DONE".
cd /workspace/avito || exit 1
log() { echo "CPUI2V5 $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
SC=/workspace/agents/main/build_item2vec_recent.py; OUT=/workspace/agents/main/i2v_recent
TR=$(for d in $(ls -d data/compact/train_*_*); do printf -- "--split %s " "$d"; done)
log "armed (pid $$)"
v=B2fair
rm -rf /dev/shm/i2v_$v; log "$v start (--min-count 2)"
nice -n 19 env OMP_NUM_THREADS=2 .venv/bin/python -I $SC $TR --split data/compact/val --score data/compact/val --drop-shown --no-vectors \
  --workers 16 --min-count 2 --out /dev/shm/i2v_$v > runs/cpu_i2v_$v.log 2>&1 \
  && mkdir -p $OUT/$v && cp /dev/shm/i2v_$v/*_i2v.parquet $OUT/$v/ && log "$v done ($(tail -1 runs/cpu_i2v_$v.log | cut -c1-110))" \
  || log "$v FAILED ($(tail -2 runs/cpu_i2v_$v.log | tr '\n' ' ' | cut -c1-200))"
rm -rf /dev/shm/i2v_$v
echo "CPUI2V5 DONE" >> runs/s19_markers.log
