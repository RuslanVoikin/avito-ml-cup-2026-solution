#!/bin/bash
# s32 RECOVERY (2026-11-17 ~22:40 MSK). nn-341 died with CUDA OOM at ~19:00 UTC on GPU 0. Cause: the main line's
# held-out rescoring of nn-272 (jobs/s24_ho272.sh, ruler step 1) ran on the same GPU next to the stack arm; the peak went over 23.6 GB.
# The original orchestrator (jobs/s24_s32.sh, MODE=waves) has no OOM re-run in waves mode, so it is stopped by PID (80526), while
# nn-342 (python PID 101598) keeps training. New schedule, ONE stack arm per GPU at any time:
#   GPU 0: nn-341 (re-run now, seed 2401) -> nn-344 (seed 2404)      GPU 1: nn-342 (running) -> nn-343 (seed 2403)
# then the original read-out (r25 over the 4 seed pairs vs nn-331..334) and "S32 DONE". Recipe and flags exactly as jobs/s24_s32.sh.
#   setsid -f nohup bash jobs/s24_s32r.sh > runs/s24_s32r.out 2>&1 < /dev/null
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "S32 $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
fin() { echo "S32 DONE" >> runs/s19_markers.log; }
R=(nn-341 nn-342 nn-343 nn-344); C=(nn-331 nn-332 nn-333 nn-334); SEEDS=(2401 2402 2403 2404)
P342=${P342:-101598}
if [ -e runs/nn-343 ] || [ -e runs/nn-344 ]; then log "STOP (recovery): nn-343 / nn-344 already exist"; fin; exit 1; fi
TRAIN=$(ls -d data/compact/train_*_* | tr '\n' ' '); ALL=$(for d in $TRAIN; do printf -- "--train %s " "$d"; done)
K16="--amp fp16 --ema 0.999 --distill runs/teacher16 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 12 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states"
COMMON="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --hist-mask 0.15 --mask-aux 1.0"
VN="--i2v-dir runs/multi_clean_tables --i2v-cos 64:192 --xfeat-dir /workspace/avito/xfeat_f5n --xfeat-host --stop-aux 0.3"
HD="--f5-head 64 --f5-head-in static"; ST="--interleave --key-mix"
run() { gpu=$1; out=$2; seed=$3
  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -I scripts/train_nn.py $ALL $K16 $VN $HD $ST --cross-layers 4 --hist-layers 3 --d 192 $COMMON --seed "$seed" --out "runs/$out" > "runs/$out.log" 2>&1; }
log "recovery (pid $$): nn-341 was OOM-killed by the ho272 rescoring on GPU 0; re-running nn-341 on GPU 0 now; nn-342 (pid $P342) continues on GPU 1"
[ -e runs/nn-341-oom ] || mv runs/nn-341 runs/nn-341-oom
[ -f runs/nn-341.log ] && mv runs/nn-341.log runs/nn-341-oom.log
run 0 nn-341 2401 & p341=$!
( while kill -0 "$P342" 2>/dev/null; do sleep 60; done; log "nn-342 finished -> nn-343 on GPU 1"; run 1 nn-343 2403 ) & p1=$!
wait $p341; log "nn-341 finished -> nn-344 on GPU 0"
run 0 nn-344 2404
wait $p1
for r in "${R[@]}"; do
  log "$r: $(python3 -I -c "import json; j = json.load(open('runs/$r/run.json')); print('snap_val', round(j.get('snap_val', 0), 5), 'interleave', j.get('interleave'), 'key_mix', j.get('key_mix'), 'cols', j.get('f5_cols'), 'seed', j.get('seed'))" 2>/dev/null || echo missing) test_snap $([ -f runs/$r/test_scores_snap.npy ] && echo yes || echo NO)"
done
PAIRS=""; for i in 0 1 2 3; do [ -f runs/${R[$i]}/val_scores_snap.npy ] && PAIRS="$PAIRS --pair runs/${C[$i]}/val_scores_snap.npy,runs/${R[$i]}/val_scores_snap.npy"; done
if [ -n "$PAIRS" ]; then
  nice -n 19 .venv/bin/python -I runs/proposals/r25_pair_readout.py data/compact/val --name s32-unified-stack $PAIRS > runs/s32_val_stack.txt 2>&1
  log "s32_val_stack: $(grep -o 'verdict[^:]*: .*' runs/s32_val_stack.txt | tail -1)"
fi
log "free $(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9) GB"
fin
