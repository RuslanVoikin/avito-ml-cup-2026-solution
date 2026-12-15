#!/bin/bash
# s47d = wave 2 of s47 SWITCHED to teacher16 (research round 28, 2026-11-21; only if the switch is chosen). Wave 1 (teacher17
# students nn-501 / 502) was REJECTED by the pre-registered rule (pair -0.00053 +- 0.00054, log-rank t -1.39; production blends
# -0.00043 / -0.00054), so the running teacher17 wave 2 (nn-503 / 504) would read capacity + age mask confounded with a negative
# teacher. This job trains the CLEAN capacity arm: nn-505 / nn-506 = the S31 recipe under teacher16 exactly as twins nn-333 / 334
# (seeds 2403 / 2404) but 16 ep, depth 5+4 and --i2v-age-mask 0.009,0.025,0.50,0.88; one run per GPU (deep peak 12.5 GiB,
# smoke-tested 11:22 UTC with teacher17). Arm it FIRST (it waits until no train_nn.py runs), then stop s24_s47c.sh and 503 / 504.
# Markers "S47D HH:MM ..."; copy as jobs/s24_s47d.sh.
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "S47D $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
fin() { echo "S47D DONE" >> runs/s19_markers.log; }
PY=.venv/bin/python
[ "$(md5sum < src/avito/nn.py | cut -c1-8)" = 3dca47ad ] && [ "$(md5sum < scripts/train_nn.py | cut -c1-8)" = 85b890df ] \
  || { log "STOP: unexpected code md5"; fin; exit 1; }
log "armed (pid $$): clean capacity arm nn-505 / 506 under teacher16 (16 ep, 5+4, age mask); waits until no train_nn.py runs"
until ! pgrep -f "[s]cripts/(train|rescore)_nn.py" > /dev/null; do sleep 15; done
for r in nn-505 nn-506; do [ -e runs/$r ] && { log "STOP: runs/$r exists"; fin; exit 1; }; done
free=$(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9); [ "${free:-0}" -ge 2 ] || { log "STOP: only ${free} GB free"; fin; exit 1; }
TRAIN=$(ls -d data/compact/train_*_* | tr '\n' ' '); ALL=$(for d in $TRAIN; do printf -- "--train %s " "$d"; done)
for d in $TRAIN; do [ -s runs/teacher16/$(basename $d)_scores.npy ] || { log "STOP: teacher16 $(basename $d) missing"; fin; exit 1; }; done
R=(nn-505 nn-506); SEEDS=(2403 2404); TW=(nn-333 nn-334); GPUS=(0 1)
AM="--i2v-age-mask 0.009,0.025,0.50,0.88"
KDB="--amp fp16 --ema 0.999 --distill runs/teacher16 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states"
COMMON="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --hist-mask 0.15 --mask-aux 1.0 --d 192"
S31="--i2v-dir runs/multi_clean_tables --i2v-cos 64:192 --xfeat-dir /workspace/avito/xfeat_f5n --xfeat-host --stop-aux 0.3 --f5-head 64 --f5-head-in static"
run() { i=$1; CUDA_VISIBLE_DEVICES=${GPUS[$i]} $PY -I scripts/train_nn.py $ALL $KDB --epochs 16 $S31 --cross-layers 5 --hist-layers 4 $AM \
  $COMMON --seed "${SEEDS[$i]}" --out "runs/${R[$i]}" > "runs/${R[$i]}.log" 2>&1; }
info() { r=$1; $PY -I -c "import json; j = json.load(open('runs/$r/run.json')); print('snap_val', round(j.get('snap_val', 0), 5), 'epochs', j.get('epochs'), 'depth', j.get('cross_layers'), j.get('hist_layers'), 'seed', j.get('seed'), 'distill', j.get('distill'), 'age_mask', j.get('i2v_age_mask'))" 2>/dev/null || echo missing; }
log "start: nn-505 (GPU 0) / nn-506 (GPU 1), teacher16, 16 ep, depth 5+4, age mask"
run 0 & sleep 60; run 1 &
sleep 1500
for r in "${R[@]}"; do grep -q '"step": 8000' runs/$r.log && log "$r alive: $(grep '"step": 8000' runs/$r.log | cut -c1-120)" \
  || log "WARNING: $r has no step-8000 eval after 25 min ($(tail -1 runs/$r.log | cut -c1-100))"; done
wait
for i in 0 1; do log "${R[$i]}: $(info ${R[$i]}) (twin ${TW[$i]})"; done
log "ready for pull (${R[*]})"
t0=$(date +%s)
until [ -f runs/S47D_PULLED ]; do [ $(( $(date +%s) - t0 )) -ge 5400 ] && { log "no S47D_PULLED within 90 min -> release"; break; }; sleep 30; done
fin
