#!/bin/bash
# s31 "f5n + head" family (2026-11-17 ~12:05 MSK; after #95, the blend built on
# the f5n students nn-312 / 314 and the f5-head students nn-292 / 294). Four FULL-DATA students (no hold-out: the 66,475 randomized,
# most test-like train feeds stay in training) of the combined design never run before:
#   f5n columns (xfeat_f5n: 15 f5 + 4 next-appearance) + f5 HEAD outside KD over all 19 columns (--f5-head 64 --f5-head-in static),
#   teacher16 (the head carries what the teacher lacks: beta 1.04 at f5r), nn-254 recipe otherwise (= nn-292 / nn-314 configs up to
#   teacher / head / xfeat dir), 12 epochs, new seeds 2401-2404 -> nn-331 / nn-333 on GPU 0, nn-332 / nn-334 on GPU 1 (~8 h, as s29).
# The four become final blend members via runs/proposals/build_c89n_blend.sh (beta_n measured label-free on the TEST rows).
# Prefix s24_ keeps the finalizer alive. Markers "S31 ..."; ends with "S31 DONE".
#   setsid nohup bash jobs/s24_s31.sh > runs/s24_s31.out 2>&1 < /dev/null &
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "S31 $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
R1=${R1:-nn-331}; R2=${R2:-nn-332}; R3=${R3:-nn-333}; R4=${R4:-nn-334}
log "armed (pid $$)"
pgrep -f "[s]cripts/train_nn.py" > /dev/null && { log "STOP: a train_nn.py is running"; echo "S31 DONE" >> runs/s19_markers.log; exit 1; }
[ "$(ls runs/teacher16/train_*_scores.npy 2>/dev/null | wc -l)" = 8 ] || { log "STOP: runs/teacher16 incomplete"; echo "S31 DONE" >> runs/s19_markers.log; exit 1; }
[ "$(ls /workspace/avito/xfeat_f5n/*_x.npy 2>/dev/null | wc -l)" = 10 ] || { log "STOP: xfeat_f5n incomplete"; echo "S31 DONE" >> runs/s19_markers.log; exit 1; }
[ -d runs/multi_clean_tables ] || { log "STOP: no runs/multi_clean_tables"; echo "S31 DONE" >> runs/s19_markers.log; exit 1; }
free=$(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9)
[ "${free:-0}" -ge 3 ] || { log "STOP: only ${free} GB free (4 runs need ~1.4 GB + smoke)"; echo "S31 DONE" >> runs/s19_markers.log; exit 1; }
TRAIN=$(ls -d data/compact/train_*_* | tr '\n' ' '); ALL=$(for d in $TRAIN; do printf -- "--train %s " "$d"; done)
K16="--amp fp16 --ema 0.999 --distill runs/teacher16 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 12 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states"
COMMON="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --hist-mask 0.15 --mask-aux 1.0"
VN="--i2v-dir runs/multi_clean_tables --i2v-cos 64:192 --xfeat-dir /workspace/avito/xfeat_f5n --xfeat-host --stop-aux 0.3"
HD="--f5-head 64 --f5-head-in static"
run() { gpu=$1; out=$2; seed=$3
  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -I scripts/train_nn.py $ALL $K16 $VN $HD --cross-layers 4 --hist-layers 3 --d 192 $COMMON --seed "$seed" --out "runs/$out" > "runs/$out.log" 2>&1; }
# CUDA smoke of the exact arm on one chunk (3 min): the head must read all 19 xfeat_f5n columns, teacher16, no hold-out
KS="${K16/--eval-every 8000/--eval-every 300}"; rm -rf runs/smoke-s31
CUDA_VISIBLE_DEVICES=0 timeout 1800 .venv/bin/python -I scripts/train_nn.py --train data/compact/train_000_063 $KS $VN $HD --max-minutes 3 --cross-layers 4 --hist-layers 3 --d 192 $COMMON --seed 1 --out runs/smoke-s31 > runs/smoke-s31.log 2>&1 \
  || { log "STOP: CUDA smoke failed (runs/smoke-s31.log)"; echo "S31 DONE" >> runs/s19_markers.log; exit 1; }
python3 -I -c "
import json; j = json.load(open('runs/smoke-s31/run.json'))
c = j.get('f5_cols') or [0, 0]
assert j.get('f5_head') == 64 and c[1] - c[0] == 19 and j.get('f5_head_in') == 'static', j.get('f5_cols')
assert 'xfeat_f5n' in j.get('xfeat_dir', '') and j.get('distill') == 'runs/teacher16' and not j.get('holdout_randp'), (j.get('xfeat_dir'), j.get('distill'))
print('f5_cols', c, 'params', j.get('parameters'))" >> runs/smoke-s31.log 2>&1 \
  || { log "STOP: smoke run.json is not the planned arm (runs/smoke-s31.log)"; echo "S31 DONE" >> runs/s19_markers.log; exit 1; }
log "smoke OK ($(tail -1 runs/smoke-s31.log)); starting $R1 / $R3 (seeds 2401 / 2403, GPU 0) and $R2 / $R4 (seeds 2402 / 2404, GPU 1)"
rm -rf runs/smoke-s31
[ -e runs/$R1 ] || run 0 $R1 2401 &
sleep 60; [ -e runs/$R2 ] || run 1 $R2 2402 &
sleep 60; [ -e runs/$R3 ] || run 0 $R3 2403 &
sleep 60; [ -e runs/$R4 ] || run 1 $R4 2404 &
wait
for r in $R1 $R2 $R3 $R4; do
  log "$r: $(python3 -I -c "import json; j = json.load(open('runs/$r/run.json')); print('snap_val', round(j.get('snap_val', 0), 5), 'f5_head', j.get('f5_head'), 'cols', j.get('f5_cols'), 'seed', j.get('seed'))" 2>/dev/null || echo missing) test_snap $([ -f runs/$r/test_scores_snap.npy ] && echo yes || echo NO)"
done
log "free $(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9) GB"
echo "S31 DONE" >> runs/s19_markers.log
