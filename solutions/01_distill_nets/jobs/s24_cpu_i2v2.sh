#!/bin/bash
# CPU night job #2 (2026-11-18 ~20:32 MSK). CPU ONLY, nice 19. Follow-up of the
# i2v variant B (val / test histories x5: B - A +3.1e-4, lr t 1.90, mostly via coverage):
#   B2 = baseline corpus with --min-count 2 (is B's edge just coverage of rare / new items?)
#   B3 = --recent-repeat 10 (dose of the recency weight)
#   D2 = baseline corpus, --dim 128 --window 10 (capacity)
# All --drop-shown --no-vectors; outputs /dev/shm, small parquets -> /workspace/agents/main/i2v_recent/<V>/. B2 starts at once (16 workers);
# B3 and D2 start in parallel (20 workers each) once no train / rescore process runs (s34 v2 done). Prefix s24_ keeps the box up.
# Markers "CPUI2V2 ..."; ends with "CPUI2V2 DONE".   copy as jobs/s24_cpu_i2v2.sh; setsid -f nohup bash jobs/s24_cpu_i2v2.sh > runs/s24_cpu_i2v2.out 2>&1 < /dev/null
cd /workspace/avito || exit 1
log() { echo "CPUI2V2 $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
SC=/workspace/agents/main/build_item2vec_recent.py; OUT=/workspace/agents/main/i2v_recent; mkdir -p $OUT
TR=$(for d in $(ls -d data/compact/train_*_*); do printf -- "--split %s " "$d"; done)
COMMON="$TR --split data/compact/val --split data/compact/test --score data/compact/val --score data/compact/test --drop-shown --no-vectors"
runv() { v=$1; w=$2; shift 2
  rm -rf /dev/shm/i2v_$v; log "$v start ($*; workers $w)"
  nice -n 19 env OMP_NUM_THREADS=2 .venv/bin/python -I $SC $COMMON --workers $w "$@" --out /dev/shm/i2v_$v > runs/cpu_i2v_$v.log 2>&1 \
    && mkdir -p $OUT/$v && cp /dev/shm/i2v_$v/*_i2v.parquet $OUT/$v/ && log "$v done ($(tail -1 runs/cpu_i2v_$v.log | cut -c1-110))" \
    || log "$v FAILED ($(tail -2 runs/cpu_i2v_$v.log | tr '\n' ' ' | cut -c1-200))"
  rm -rf /dev/shm/i2v_$v; }
log "armed (pid $$)"
runv B2 16 --min-count 2 &
p1=$!
until ! pgrep -f "[s]cripts/(train|rescore)_nn.py" > /dev/null; do sleep 60; done
log "GPU work finished -> B3 and D2"
runv B3 20 --recent-repeat 10 &
p2=$!
runv D2 20 --dim 128 --window 10 &
p3=$!
wait $p1 $p2 $p3
log "free $(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9) GB"
echo "CPUI2V2 DONE" >> runs/s19_markers.log
