#!/bin/bash
# s47b = RESUME of s47 (research round 28, 2026-11-21 ~11:20 UTC). s47 (jobs/s24_s47.sh, md5 156a4668) stopped at 11:11 only
# because its teacher17 sanity heredoc called the SYSTEM python3 (no pyarrow / avito deps). Phase 1 (14 members rescored on the
# 8 train chunks) and make_teacher had finished: runs/teacher17 holds all 8 chunks (byte sizes identical to teacher16), the
# rescored members are still in /dev/shm/s47. This script re-runs the sanity with .venv/bin/python (+ a row-alignment check
# against teacher16), then phase 3 exactly as s47 with AGEMASK=1 (user's order 11-21: the long-deep pair 503 / 504 gets
# --i2v-age-mask 0.009,0.025,0.50,0.88). Markers "S47B HH:MM ..." so that the new puller cannot match the old "S47 11:11 STOP".
# Copy as jobs/s24_s47b.sh; needs runs/GO_S47 (set 09:59).
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "S47B $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
fin() { echo "S47B DONE" >> runs/s19_markers.log; }
PY=.venv/bin/python
[ "$(md5sum < src/avito/nn.py | cut -c1-8)" = 3dca47ad ] && [ "$(md5sum < scripts/train_nn.py | cut -c1-8)" = 85b890df ] \
  || { log "STOP: unexpected code md5"; fin; exit 1; }
[ -f runs/GO_S47 ] || { log "STOP: no runs/GO_S47"; fin; exit 1; }
log "armed (pid $$): resume of s47 from the teacher17 sanity (AGEMASK=1 for 503 / 504)"
until ! pgrep -f "[s]cripts/(train|rescore)_nn.py" > /dev/null; do sleep 60; done
M=(nn-292 nn-294 nn-311 nn-313 nn-312 nn-314 nn-401 nn-402 nn-403 nn-404 nn-331 nn-332 nn-333 nn-334)
W=(0.1 0.1 0.1 0.1 0.033333 0.033333 0.033333 0.033333 0.033333 0.033333 0.1 0.1 0.1 0.1)    # 124's family shares
S=/dev/shm/s47
for r in nn-501 nn-502 nn-503 nn-504; do [ -e runs/$r ] && { log "STOP: runs/$r exists"; fin; exit 1; }; done
free=$(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9); [ "${free:-0}" -ge 3 ] || { log "STOP: only ${free} GB free"; fin; exit 1; }
TRAIN=$(ls -d data/compact/train_*_* | tr '\n' ' '); ALL=$(for d in $TRAIN; do printf -- "--train %s " "$d"; done)
for d in $TRAIN; do c=$(basename $d)
  [ "$(stat -c %s runs/teacher17/${c}_scores.npy 2>/dev/null)" = "$(stat -c %s runs/teacher16/${c}_scores.npy)" ] \
    || { log "STOP: teacher17 $c missing or wrong size"; fin; exit 1; }; done
for m in "${M[@]}"; do [ -s $S/$m-trc/val_scores.npy ] || { log "STOP: $S/$m-trc/val_scores.npy missing"; fin; exit 1; }; done
# ---- phase 2 (sanity only; make_teacher already done at 11:11): val analogue >= 0.3980, finite, row-aligned with teacher16
$PY -I - "$S" "${M[*]}" "${W[*]}" >> runs/teacher17.log 2>&1 <<'PY' || { log "STOP: teacher17 sanity failed (runs/teacher17.log)"; fin; exit 1; }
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
a = np.load("runs/teacher17/train_000_063_scores.npy").astype(np.float64)
b = np.load("runs/teacher16/train_000_063_scores.npy").astype(np.float64)
finite = bool(np.isfinite(a).all()); r = float(np.corrcoef(a, b)[0, 1]) if finite else float("nan")
print("teacher17 vs teacher16 row corr (train_000_063)", round(r, 4), "| finite", finite)
assert nd >= 0.3980, nd
assert finite and r >= 0.5, r
PY
log "teacher17 OK: $(grep 'val analogue' runs/teacher17.log | tail -1) | $(grep 'row corr' runs/teacher17.log | tail -1 | cut -d' ' -f6-)"
rm -rf $S
# ---- phase 3: four S31 twins under teacher17 (2 standard, 2 long-deep with the age mask) -- identical to s47 with AGEMASK=1
R=(nn-501 nn-503 nn-502 nn-504); SEEDS=(2401 2403 2402 2404); TW=(nn-331 nn-333 nn-332 nn-334); EP=(12 16 12 16); CL=(4 5 4 5); HL=(3 4 3 4); GPUS=(0 0 1 1)
AM=("" "--i2v-age-mask 0.009,0.025,0.50,0.88" "" "--i2v-age-mask 0.009,0.025,0.50,0.88")
KDB="--amp fp16 --ema 0.999 --distill runs/teacher17 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states"
COMMON="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --hist-mask 0.15 --mask-aux 1.0 --d 192"
S31="--i2v-dir runs/multi_clean_tables --i2v-cos 64:192 --xfeat-dir /workspace/avito/xfeat_f5n --xfeat-host --stop-aux 0.3 --f5-head 64 --f5-head-in static"
run() { i=$1; CUDA_VISIBLE_DEVICES=${GPUS[$i]} $PY -I scripts/train_nn.py $ALL $KDB --epochs ${EP[$i]} $S31 --cross-layers ${CL[$i]} \
  --hist-layers ${HL[$i]} ${AM[$i]} $COMMON --seed "${SEEDS[$i]}" --out "runs/${R[$i]}" > "runs/${R[$i]}.log" 2>&1; }
rm -rf runs/smoke-s47a runs/smoke-s47b
( nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 -l 5 > runs/smoke-s47.mem ) & MON=$!
for x in a b; do CUDA_VISIBLE_DEVICES=0 timeout 1800 $PY -I scripts/train_nn.py --train data/compact/train_000_063 \
  ${KDB/--eval-every 8000/--eval-every 300} --epochs 12 $S31 --cross-layers 5 --hist-layers 4 ${AM[1]} --max-minutes 3 $COMMON --seed 1 --out runs/smoke-s47$x > runs/smoke-s47$x.log 2>&1 & done
for p in $(jobs -p); do [ "$p" = "$MON" ] || wait "$p"; done; kill $MON 2>/dev/null; peak=$(sort -n runs/smoke-s47.mem | tail -1)
for x in a b; do $PY -I -c "
import json; j = json.load(open('runs/smoke-s47$x/run.json'))
assert j.get('distill') == 'runs/teacher17' and j['cross_layers'] == 5 and j.get('f5_head') == 64, j
print('params', j.get('parameters'), 'age_mask', j.get('i2v_age_mask'))" >> runs/smoke-s47$x.log 2>&1 || { log "STOP: smoke $x failed"; fin; exit 1; }; done
log "smoke OK (peak GPU-0 memory of the deep pair ${peak} MiB; $(tail -1 runs/smoke-s47a.log | cut -c1-80))"
rm -rf runs/smoke-s47a runs/smoke-s47b runs/smoke-s47.mem
if [ "${peak:-99999}" -le 23800 ]; then log "training: 4 students in parallel"; for i in 0 1 2 3; do [ $i -gt 0 ] && sleep 60; run $i & done; wait
else log "peak ${peak} MiB > 23800 -> waves"; run 0 & sleep 60; run 2 & wait; run 1 & sleep 60; run 3 & wait; fi
for i in 0 1 2 3; do r=${R[$i]}
  log "$r: $($PY -I -c "import json; j = json.load(open('runs/$r/run.json')); print('snap_val', round(j.get('snap_val', 0), 5), 'epochs', j.get('epochs'), 'depth', j.get('cross_layers'), j.get('hist_layers'), 'seed', j.get('seed'), 'age_mask', j.get('i2v_age_mask'))" 2>/dev/null || echo missing) (twin ${TW[$i]})"
done
log "ready for pull (${R[*]}, teacher17)"
t0=$(date +%s)
until [ -f runs/S47_PULLED ]; do [ $(( $(date +%s) - t0 )) -ge 5400 ] && { log "no S47_PULLED within 90 min -> release"; break; }; sleep 30; done
fin
