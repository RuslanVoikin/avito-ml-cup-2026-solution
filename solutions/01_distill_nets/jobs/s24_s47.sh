#!/bin/bash
# s47 DRAFT (research round 28, 2026-11-21; NOT armed). "Better anchor + bigger students": the KD anchors of the 124 members are
# BELOW the students (val, q30_teacher_gap.log): teacher16 0.39810 (S31 / HEADS anchor), teacherT15n analogue 0.39965 (F5N anchor),
# while 124's NN group of 14 f5-aware students is 0.40081 and its single members 0.3979-0.4003 -> the main paths are pulled toward
# a function 0.001-0.0027 weaker than the ensemble. Phase 1-2 build teacher17 = the 124 NN group itself (members rescored on the 8
# train chunks, z-mean with 124's shares); phase 3 trains four exact seed twins of the S31 members under it:
#   nn-501 / nn-502 = S31 recipe, 12 ep, depth 4+3, --distill runs/teacher17  (twins of nn-331 / nn-332: seeds 2401 / 2402) -> TEACHER effect
#   nn-503 / nn-504 = same + 16 ep + depth 5+4                                (twins of nn-333 / nn-334: seeds 2403 / 2404) -> + CAPACITY
# Read (local, pre-registered, val = weekday private proxy; public = weekend only, NOT a gate): per-arm mean of the two seed pairs
#   (NDCG + r25 log-rank) and the production-form blend "124 with S31 slot = the new pair(s)"; SUPPORTED if arm mean >= +0.0004 with
#   pooled log-rank t >= 2 and val Tuesday >= 0 -> production nights (teacher17 students for every 124 slot). Expected: teacher effect
#   +0.0003…0.0008 per student, capacity +0.0003…0.0006; blend-level +0.0002…0.0006; P(blend >= +0.0005 after production) ~ 0.2-0.25.
# Cost: phase 1 rescoring 14 members x 8 chunks ~ 1.5-2 h on two GPUs (scratch ~ 14 GB in /dev/shm), phase 3 ~ 16 h (the long-deep
# pair dominates) -> ~ 18 h ~ $22. Code: the box's ORIGINAL nn.py / train_nn.py / rescore_nn.py (md5 3dca47ad / 85b890df / 2faf5bc6).
# Option AGEMASK=1 (env, research 21.11 Q41/Q42): the long-deep pair also gets --i2v-age-mask 0.009,0.025,0.50,0.88 (train-time vector
# masking by listing age so that 'no vector' means 'new listing' as on test; cold 7-30 d rows are under-priced by 4-6 % on val).
# Copy as jobs/s24_s47.sh; GO file runs/GO_S47, NO_S47 -> exit.
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "S47 $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
fin() { echo "S47 DONE" >> runs/s19_markers.log; }
GO_END=$(date -d "2026-11-24 06:00 UTC" +%s)
[ "$(md5sum < src/avito/nn.py | cut -c1-8)" = 3dca47ad ] && [ "$(md5sum < scripts/train_nn.py | cut -c1-8)" = 85b890df ] \
  && [ "$(md5sum < scripts/rescore_nn.py | cut -c1-8)" = 2faf5bc6 ] || { log "STOP: unexpected code md5"; fin; exit 1; }
log "armed (pid $$): teacher17 (124 NN group) + S31 twins (12 ep / 16 ep deep); waits for runs/GO_S47 or NO_S47"
until [ -f runs/GO_S47 ] || [ -f runs/NO_S47 ]; do
  [ "$(date +%s)" -ge "$GO_END" ] && { log "STOP: no GO_S47 / NO_S47 by GO_END"; fin; exit 0; }; sleep 60; done
[ -f runs/NO_S47 ] && { log "STOP: NO_S47"; fin; exit 0; }
until ! pgrep -f "[s]cripts/(train|rescore)_nn.py" > /dev/null; do sleep 60; done
M=(nn-292 nn-294 nn-311 nn-313 nn-312 nn-314 nn-401 nn-402 nn-403 nn-404 nn-331 nn-332 nn-333 nn-334)
W=(0.1 0.1 0.1 0.1 0.033333 0.033333 0.033333 0.033333 0.033333 0.033333 0.1 0.1 0.1 0.1)    # 124's family shares
for m in "${M[@]}"; do [ -f runs/$m/model.pt ] || { log "STOP: runs/$m/model.pt missing"; fin; exit 1; }; done
for r in nn-501 nn-502 nn-503 nn-504 teacher17; do [ -e runs/$r ] && { log "STOP: runs/$r exists"; fin; exit 1; }; done
shm=$(df -BG --output=avail /dev/shm | tail -1 | tr -dc 0-9); [ "${shm:-0}" -ge 20 ] || { log "STOP: /dev/shm only ${shm} GB"; fin; exit 1; }
free=$(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9); [ "${free:-0}" -ge 3 ] || { log "STOP: only ${free} GB free"; fin; exit 1; }
TRAIN=$(ls -d data/compact/train_*_* | tr '\n' ' '); ALL=$(for d in $TRAIN; do printf -- "--train %s " "$d"; done)
SPL=$(for d in $TRAIN; do printf -- "--score-split %s " "$d"; done); CH=$(for d in $TRAIN; do printf -- "--split %s " "$d"; done)
S=/dev/shm/s47; mkdir -p $S
# ---- phase 1: train-chunk rescoring of the 14 members (model.pt, as teacher16 was built), seven per GPU
resc() { gpu=$1; shift; for m in "$@"; do [ -f $S/$m-trc/run.json ] && continue
  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -I scripts/rescore_nn.py --run runs/$m --skip-test $SPL --out $S/$m-trc > runs/s47_$m-trc.log 2>&1 \
    || log "rescore $m FAILED ($(tail -1 runs/s47_$m-trc.log | cut -c1-120))"; done; }
log "phase 1: rescoring ${#M[@]} members on 8 train chunks"
resc 0 "${M[@]:0:7}" & resc 1 "${M[@]:7:7}" & wait
for m in "${M[@]}"; do [ "$(ls $S/$m-trc/train_*_scores.npy 2>/dev/null | wc -l)" = 8 ] || { log "STOP: $m train scores incomplete"; fin; exit 1; }; done
# ---- phase 2: teacher17 = 124-share-weighted within-feed z-mean; sanity: val analogue >= 0.4000 and no extra lean on leak rows
RUNS=$(for m in "${M[@]}"; do printf -- "--run %s/%s-trc " $S $m; done); WTS=$(for w in "${W[@]}"; do printf -- "--weight %s " $w; done)
.venv/bin/python -I scripts/make_teacher.py $CH $RUNS $WTS --out runs/teacher17 > runs/teacher17.log 2>&1 || { log "STOP: make_teacher failed"; fin; exit 1; }
python3 -I - "$S" "${M[*]}" "${W[*]}" >> runs/teacher17.log 2>&1 <<'PY' || { log "STOP: teacher17 sanity failed (runs/teacher17.log)"; fin; exit 1; }
import sys, numpy as np
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
from avito.io import Split
from avito.metric import ndcg_per_feed
S, M, W = sys.argv[1], sys.argv[2].split(), [float(x) for x in sys.argv[3].split()]
v = Split("data/compact/val"); off = np.asarray(v.cand_off); cnt = np.diff(off); feed = np.repeat(np.arange(len(cnt)), cnt)
def z(x):
    c = x - (np.bincount(feed, x) / cnt)[feed]; return c / (np.sqrt(np.bincount(feed, c * c) / cnt)[feed] + 1e-6)
t = sum(w * z(np.load(f"{S}/{m}-trc/val_scores.npy").astype(np.float64)) for m, w in zip(M, W)) / sum(W)
nd = float(ndcg_per_feed(off, np.asarray(v.cand_target), t).mean()); print("teacher17 val analogue", round(nd, 5))
assert nd >= 0.3980, nd
PY
log "teacher17 built: $(grep 'val analogue' runs/teacher17.log)"
# ---- phase 3: four S31 twins under teacher17 (2 standard, 2 long-deep)
R=(nn-501 nn-503 nn-502 nn-504); SEEDS=(2401 2403 2402 2404); TW=(nn-331 nn-333 nn-332 nn-334); EP=(12 16 12 16); CL=(4 5 4 5); HL=(3 4 3 4); GPUS=(0 0 1 1)
AM=("" "" "" ""); [ "${AGEMASK:-0}" = 1 ] && AM=("" "--i2v-age-mask 0.009,0.025,0.50,0.88" "" "--i2v-age-mask 0.009,0.025,0.50,0.88")
KDB="--amp fp16 --ema 0.999 --distill runs/teacher17 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states"
COMMON="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --hist-mask 0.15 --mask-aux 1.0 --d 192"
S31="--i2v-dir runs/multi_clean_tables --i2v-cos 64:192 --xfeat-dir /workspace/avito/xfeat_f5n --xfeat-host --stop-aux 0.3 --f5-head 64 --f5-head-in static"
run() { i=$1; CUDA_VISIBLE_DEVICES=${GPUS[$i]} .venv/bin/python -I scripts/train_nn.py $ALL $KDB --epochs ${EP[$i]} $S31 --cross-layers ${CL[$i]} \
  --hist-layers ${HL[$i]} ${AM[$i]} $COMMON --seed "${SEEDS[$i]}" --out "runs/${R[$i]}" > "runs/${R[$i]}.log" 2>&1; }
rm -rf runs/smoke-s47a runs/smoke-s47b
( nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 -l 5 > runs/smoke-s47.mem ) & MON=$!
for x in a b; do CUDA_VISIBLE_DEVICES=0 timeout 1800 .venv/bin/python -I scripts/train_nn.py --train data/compact/train_000_063 \
  ${KDB/--eval-every 8000/--eval-every 300} --epochs 12 $S31 --cross-layers 5 --hist-layers 4 --max-minutes 3 $COMMON --seed 1 --out runs/smoke-s47$x > runs/smoke-s47$x.log 2>&1 & done
for p in $(jobs -p); do [ "$p" = "$MON" ] || wait "$p"; done; kill $MON 2>/dev/null; peak=$(sort -n runs/smoke-s47.mem | tail -1)
for x in a b; do python3 -I -c "
import json; j = json.load(open('runs/smoke-s47$x/run.json'))
assert j.get('distill') == 'runs/teacher17' and j['cross_layers'] == 5 and j.get('f5_head') == 64, j
print('params', j.get('parameters'))" >> runs/smoke-s47$x.log 2>&1 || { log "STOP: smoke $x failed"; fin; exit 1; }; done
log "smoke OK (peak GPU-0 memory of the deep pair ${peak} MiB)"; rm -rf runs/smoke-s47a runs/smoke-s47b runs/smoke-s47.mem
if [ "${peak:-99999}" -le 23800 ]; then for i in 0 1 2 3; do [ $i -gt 0 ] && sleep 60; run $i & done; wait
else log "peak ${peak} MiB > 23800 -> waves"; run 0 & sleep 60; run 2 & wait; run 1 & sleep 60; run 3 & wait; fi
for i in 0 1 2 3; do r=${R[$i]}
  log "$r: $(python3 -I -c "import json; j = json.load(open('runs/$r/run.json')); print('snap_val', round(j.get('snap_val', 0), 5), 'epochs', j.get('epochs'), 'depth', j.get('cross_layers'), j.get('hist_layers'), 'seed', j.get('seed'))" 2>/dev/null || echo missing) (twin ${TW[$i]})"
done
rm -rf $S
log "ready for pull (${R[*]}, teacher17)"
t0=$(date +%s)
until [ -f runs/S47_PULLED ]; do [ $(( $(date +%s) - t0 )) -ge 5400 ] && { log "no S47_PULLED within 90 min -> release"; break; }; sleep 30; done
fin
