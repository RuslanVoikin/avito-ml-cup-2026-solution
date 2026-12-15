#!/bin/bash
# CPU night job (2026-11-18 ~17:17 MSK). CPU ONLY, nice 19,
# next to the s34 v2 GPU training (no GPU use). Three item2vec variants with --drop-shown (no self-leak), features for val / test candidates
# (max / mean / recent cos to history + cover), outputs in /dev/shm (RAM, 77 GB free), small parquets copied to /workspace/agents/main/i2v_recent:
#   A = baseline corpus (as runs/i2v tables), B = val / test histories x5 (recency-weighted), C = train feeds from 09-16 MSK only + val + test.
# Prefix s24_ keeps the finalizer waiting. Markers "CPUI2V ..."; ends with "CPUI2V DONE".
#   copy as /workspace/avito/jobs/s24_cpu_i2v.sh;  setsid -f nohup bash jobs/s24_cpu_i2v.sh > runs/s24_cpu_i2v.out 2>&1 < /dev/null
cd /workspace/avito || exit 1
log() { echo "CPUI2V $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
SC=/workspace/agents/main/build_item2vec_recent.py; OUT=/workspace/agents/main/i2v_recent; mkdir -p $OUT
TR=$(for d in $(ls -d data/compact/train_*_*); do printf -- "--split %s " "$d"; done)
COMMON="$TR --split data/compact/val --split data/compact/test --score data/compact/val --score data/compact/test --drop-shown --workers 24 --no-vectors"
log "armed (pid $$)"
for v in A B C; do
  case $v in A) X="" ;; B) X="--recent-repeat 5" ;; C) X="--train-min-ts 1789506000" ;; esac
  rm -rf /dev/shm/i2v_$v; log "$v start ($X)"
  nice -n 19 env OMP_NUM_THREADS=4 .venv/bin/python -I $SC $COMMON $X --out /dev/shm/i2v_$v > runs/cpu_i2v_$v.log 2>&1 \
    && mkdir -p $OUT/$v && cp /dev/shm/i2v_$v/*_i2v.parquet $OUT/$v/ && log "$v done ($(tail -1 runs/cpu_i2v_$v.log | cut -c1-120))" \
    || log "$v FAILED ($(tail -2 runs/cpu_i2v_$v.log | tr '\n' ' ' | cut -c1-200))"
  rm -rf /dev/shm/i2v_$v
done
log "free $(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9) GB"
echo "CPUI2V DONE" >> runs/s19_markers.log
