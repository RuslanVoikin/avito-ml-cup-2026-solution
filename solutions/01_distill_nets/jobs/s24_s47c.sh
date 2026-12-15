#!/bin/bash
# s47c = second RESUME of s47 (research round 28, 2026-11-21 ~11:25 UTC). s47b passed the teacher17 sanity at 11:15 (val analogue
# 0.40068, row corr with teacher16 0.9808, finite) and removed /dev/shm/s47, but its CUDA smoke put TWO deep (5+4) runs on GPU 0:
# each needs >= 11.8 GiB -> OOM -> STOP (the smoke had no fallback). The S31 recipe (4+3) fits two per GPU (s31 night), the deep
# one does not, std + deep is borderline -> WAVES: wave 1 = the standard pair nn-501 (GPU 0) / nn-502 (GPU 1), one per GPU
# (~5 h), wave 2 = the long-deep pair nn-503 / nn-504 with --i2v-age-mask (AGEMASK=1, user's order 11-21), one per GPU (~8 h).
# Smoke: one deep run (with the age mask) on GPU 0 and one standard run on GPU 1, 3 min each, peaks logged. Same recipe, seeds,
# teacher and flags as s47. Markers "S47C HH:MM ..."; copy as jobs/s24_s47c.sh; needs runs/GO_S47.
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "S47C $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
fin() { echo "S47C DONE" >> runs/s19_markers.log; }
PY=.venv/bin/python
[ "$(md5sum < src/avito/nn.py | cut -c1-8)" = 3dca47ad ] && [ "$(md5sum < scripts/train_nn.py | cut -c1-8)" = 85b890df ] \
  || { log "STOP: unexpected code md5"; fin; exit 1; }
[ -f runs/GO_S47 ] || { log "STOP: no runs/GO_S47"; fin; exit 1; }
log "armed (pid $$): resume of s47 at phase 3 in waves (AGEMASK=1 for 503 / 504)"
until ! pgrep -f "[s]cripts/(train|rescore)_nn.py" > /dev/null; do sleep 60; done
for r in nn-501 nn-502 nn-503 nn-504; do [ -e runs/$r ] && { log "STOP: runs/$r exists"; fin; exit 1; }; done
free=$(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9); [ "${free:-0}" -ge 3 ] || { log "STOP: only ${free} GB free"; fin; exit 1; }
TRAIN=$(ls -d data/compact/train_*_* | tr '\n' ' '); ALL=$(for d in $TRAIN; do printf -- "--train %s " "$d"; done)
for d in $TRAIN; do c=$(basename $d)
  [ "$(stat -c %s runs/teacher17/${c}_scores.npy 2>/dev/null)" = "$(stat -c %s runs/teacher16/${c}_scores.npy)" ] \
    || { log "STOP: teacher17 $c missing or wrong size"; fin; exit 1; }; done
grep -q "teacher17 val analogue 0.40068" runs/teacher17.log || { log "STOP: teacher17 sanity line missing"; fin; exit 1; }
# ---- phase 3 in waves: four S31 twins under teacher17 (wave 1: standard pair, wave 2: long-deep pair with the age mask)
R=(nn-501 nn-503 nn-502 nn-504); SEEDS=(2401 2403 2402 2404); TW=(nn-331 nn-333 nn-332 nn-334); EP=(12 16 12 16); CL=(4 5 4 5); HL=(3 4 3 4); GPUS=(0 0 1 1)
AM=("" "--i2v-age-mask 0.009,0.025,0.50,0.88" "" "--i2v-age-mask 0.009,0.025,0.50,0.88")
KDB="--amp fp16 --ema 0.999 --distill runs/teacher17 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states"
COMMON="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --hist-mask 0.15 --mask-aux 1.0 --d 192"
S31="--i2v-dir runs/multi_clean_tables --i2v-cos 64:192 --xfeat-dir /workspace/avito/xfeat_f5n --xfeat-host --stop-aux 0.3 --f5-head 64 --f5-head-in static"
run() { i=$1; CUDA_VISIBLE_DEVICES=${GPUS[$i]} $PY -I scripts/train_nn.py $ALL $KDB --epochs ${EP[$i]} $S31 --cross-layers ${CL[$i]} \
  --hist-layers ${HL[$i]} ${AM[$i]} $COMMON --seed "${SEEDS[$i]}" --out "runs/${R[$i]}" > "runs/${R[$i]}.log" 2>&1; }
info() { r=$1; $PY -I -c "import json; j = json.load(open('runs/$r/run.json')); print('snap_val', round(j.get('snap_val', 0), 5), 'epochs', j.get('epochs'), 'depth', j.get('cross_layers'), j.get('hist_layers'), 'seed', j.get('seed'), 'age_mask', j.get('i2v_age_mask'))" 2>/dev/null || echo missing; }
# smoke: deep (index 1 settings, with the age mask) on GPU 0, standard (index 0 settings) on GPU 1, one run per GPU as in the waves
rm -rf runs/smoke-s47d runs/smoke-s47s
( nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 -l 5 > runs/smoke-s47d.mem ) & MON0=$!
( nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1 -l 5 > runs/smoke-s47s.mem ) & MON1=$!
CUDA_VISIBLE_DEVICES=0 timeout 1800 $PY -I scripts/train_nn.py --train data/compact/train_000_063 ${KDB/--eval-every 8000/--eval-every 300} --epochs 16 $S31 \
  --cross-layers 5 --hist-layers 4 ${AM[1]} --max-minutes 3 $COMMON --seed 1 --out runs/smoke-s47d > runs/smoke-s47d.log 2>&1 & P0=$!
CUDA_VISIBLE_DEVICES=1 timeout 1800 $PY -I scripts/train_nn.py --train data/compact/train_000_063 ${KDB/--eval-every 8000/--eval-every 300} --epochs 12 $S31 \
  --cross-layers 4 --hist-layers 3 --max-minutes 3 $COMMON --seed 1 --out runs/smoke-s47s > runs/smoke-s47s.log 2>&1 & P1=$!
wait $P0; wait $P1; kill $MON0 $MON1 2>/dev/null
pk0=$(sort -n runs/smoke-s47d.mem | tail -1); pk1=$(sort -n runs/smoke-s47s.mem | tail -1)
for x in d s; do $PY -I -c "
import json; j = json.load(open('runs/smoke-s47$x/run.json')); deep = '$x' == 'd'
assert j.get('distill') == 'runs/teacher17' and j['cross_layers'] == (5 if deep else 4) and j['hist_layers'] == (4 if deep else 3), j
assert j.get('f5_head') == 64 and j.get('i2v_cos') == '64:192' and 'partial' not in j, j
assert (j.get('i2v_age_mask') == '0.009,0.025,0.50,0.88') == deep, j.get('i2v_age_mask')
print('params', j.get('parameters'), 'age_mask', j.get('i2v_age_mask'))" >> runs/smoke-s47$x.log 2>&1 || { log "STOP: smoke $x failed (runs/smoke-s47$x.log)"; fin; exit 1; }; done
log "smoke OK: deep ${pk0} MiB ($(tail -1 runs/smoke-s47d.log | cut -c1-70)), standard ${pk1} MiB ($(tail -1 runs/smoke-s47s.log | cut -c1-40))"
rm -rf runs/smoke-s47d runs/smoke-s47s runs/smoke-s47d.mem runs/smoke-s47s.mem
log "wave 1: nn-501 (GPU 0) / nn-502 (GPU 1), standard 12 ep, teacher17"
run 0 & sleep 60; run 2 & wait
log "wave 1 done: nn-501 $(info nn-501) | nn-502 $(info nn-502)"
log "wave 2: nn-503 (GPU 0) / nn-504 (GPU 1), 16 ep, depth 5+4, age mask, teacher17"
run 1 & sleep 60; run 3 & wait
for i in 0 1 2 3; do log "${R[$i]}: $(info ${R[$i]}) (twin ${TW[$i]})"; done
log "ready for pull (${R[*]}, teacher17)"
t0=$(date +%s)
until [ -f runs/S47_PULLED ]; do [ $(( $(date +%s) - t0 )) -ge 5400 ] && { log "no S47_PULLED within 90 min -> release"; break; }; sleep 30; done
fin
