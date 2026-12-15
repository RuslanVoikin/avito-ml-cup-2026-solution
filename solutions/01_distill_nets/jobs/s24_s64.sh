#!/bin/bash
# s64 (23.11 ~17:40 MSK; s64 INSTEAD of s62): display-order auxiliary loss trained FROM SCRATCH.
# Why: research_1123 cross-check of the public MIT solution github.com/hivaze/avito-personal-ranking-2026 (runs/agents/research_1123/HIVAZE.md):
#   a listwise auxiliary loss toward the PRODUCTION DISPLAY ORDER of train feeds (the order is the production ranker's output = new information;
#   our models only use position as a removed bias term) — removal from their students −0.00135 ± 0.00058 over 8 seeds. Their estimate for us
#   +0.0005…0.0015 at family level, P ≈ 0.45; a 2-epoch polish (s63 arm O) cannot refute it, only from-scratch training can.
# Runs: hold-out twins of 411..414 (the s52 / s57 recipe: teacher16 KD, 12 epochs, masked SSL hist-mask 0.15, own seeds 3101..3104) +
#   --order-aux 0.5 --order-aux-to 0.1 (temperature 10; weight per feed = 1 − P(randomized) from --holdout-randp runs/randp)
#   = nn-861..864. Code: /workspace/agents/main/hv (nn_hv.py 3fbc1b40, train_nn_hv.py da97e2f9, hv_run.py 8ff9abce; CPU smoke ALL PASS),
#   injected at run time by hv_run.py (src/ and scripts/ untouched); rescoring through hv_run.py too.
# Read (local n120 + research_1123 arms_read.py "O-scratch vs O4 = nn-411..414"): ADOPT for the production rollout if the family of 4 beats
#   O4 on the plain ruler by >= +0.0005 with log-rank t >= 3, masked >= 0 and val >= 0; also read as a direction over the record blend.
# Memory: smoke of both pairs (3 min); a GPU whose pair peaks above 23800 MiB trains its two runs one after the other.
# Cost ≈ 8.5 h training + ≈ 0.6 h rescoring ≈ 9 h × $1.196 ≈ $11 (≈ $16 sequential). Chain: after ${S64_AFTER:-S63} DONE.
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "S64 $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
fin() { echo "S64 DONE" >> runs/s19_markers.log; }
PY=.venv/bin/python
T=/workspace/agents/research_1119/maskruler; EXP=/workspace/agents/main/export_ruler_cache.py
HV=/workspace/agents/main/hv
R=(nn-861 nn-862 nn-863 nn-864); SEEDS=(3101 3102 3103 3104); GPUS=(0 0 1 1)
ARM="--hist-mask 0.15 --order-aux 0.5 --order-aux-to 0.1"
log "armed (pid $$): display-order aux FROM SCRATCH (861-864 = twins of 411-414), waits for ${S64_AFTER:-S63} DONE"
END=$(date -d "${S64_WAIT_UNTIL:-2026-11-24 09:00 UTC}" +%s)
until grep -q "^${S64_AFTER:-S63} DONE" runs/s19_markers.log; do [ "$(date +%s)" -ge "$END" ] && { log "STOP: ${S64_AFTER:-S63} never finished"; fin; exit 1; }; sleep 60; done
until ! pgrep -f "[s]cripts/(train|rescore)_nn.py|[t]rain_nn_hv.py|[s]core_rulermask" > /dev/null; do sleep 30; done
log "${S64_AFTER:-S63} done, GPUs free"
for r in "${R[@]}"; do [ -e runs/$r ] && { log "STOP: runs/$r exists"; fin; exit 1; }; done
[ "$(ls runs/randp/train_*_randp.npy 2>/dev/null | wc -l)" = 8 ] || { log "STOP: runs/randp incomplete"; fin; exit 1; }
[ "$(ls runs/teacher16/train_*_scores.npy 2>/dev/null | wc -l)" = 8 ] || { log "STOP: runs/teacher16 incomplete"; fin; exit 1; }
[ "$(ls /workspace/avito/xfeat_f5n/*_x.npy 2>/dev/null | wc -l)" = 10 ] || { log "STOP: xfeat_f5n incomplete"; fin; exit 1; }
[ -d runs/multi_clean_tables ] || { log "STOP: tables missing"; fin; exit 1; }
free=$(df -BM --output=avail /workspace | tail -1 | tr -dc 0-9); [ "${free:-0}" -ge 3000 ] || { log "STOP: only ${free} MB free (need 3000)"; fin; exit 1; }
[ "$(md5sum < src/avito/nn.py | cut -c1-8)" = 3dca47ad ] && [ "$(md5sum < scripts/train_nn.py | cut -c1-8)" = 85b890df ] || { log "STOP: unexpected code md5 (the original code must be in place)"; fin; exit 1; }
[ "$(md5sum < $HV/nn_hv.py | cut -c1-8)" = 3fbc1b40 ] && [ "$(md5sum < $HV/train_nn_hv.py | cut -c1-8)" = da97e2f9 ] && [ "$(md5sum < $HV/hv_run.py | cut -c1-8)" = 8ff9abce ] \
  || { log "STOP: hv patch md5 wrong"; fin; exit 1; }
for f in $T/score_rulermask.py $T/export_ruler_cache_masked.py $EXP; do [ -f $f ] || { log "STOP: $f missing"; fin; exit 1; }; done
TRAIN=$(ls -d data/compact/train_*_* | tr '\n' ' '); ALL=$(for d in $TRAIN; do printf -- "--train %s " "$d"; done)
SPL=$(for d in $TRAIN; do printf -- "--score-split %s " "$d"; done)
KD() { echo "--amp fp16 --ema 0.999 --distill runs/$1 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 12 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states"; }
COMMON="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --mask-aux 1.0"
VN="--i2v-dir runs/multi_clean_tables --i2v-cos 64:192 --xfeat-dir /workspace/avito/xfeat_f5n --xfeat-host --stop-aux 0.3"
HD="--f5-head 64 --f5-head-in static"
HO="--holdout-randp runs/randp --holdout-thr 0.5"
run() { local i=$1
  CUDA_VISIBLE_DEVICES=${GPUS[$i]} $PY -I $HV/hv_run.py patched $HV/train_nn_hv.py $ALL $(KD teacher16) $VN $HD $HO $ARM --cross-layers 4 --hist-layers 3 --d 192 $COMMON \
    --seed "${SEEDS[$i]}" --out "runs/${R[$i]}" > "runs/${R[$i]}.log" 2>&1; }
# ---- CUDA smoke: both pairs at once (3 min), peak memory per GPU, recipe asserts
K16S="$(KD teacher16)"; K16S="${K16S/--eval-every 8000/--eval-every 300}"; rm -rf runs/smoke-s64-*
( nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -l 5 > runs/smoke-s64.mem ) & MON=$!
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=${GPUS[$i]} timeout 1800 $PY -I $HV/hv_run.py patched $HV/train_nn_hv.py --train data/compact/train_000_063 $K16S $VN $HD $HO $ARM \
    --max-minutes 3 --cross-layers 4 --hist-layers 3 --d 192 $COMMON --seed 1 --out runs/smoke-s64-$i > runs/smoke-s64-$i.log 2>&1 &
done
for p in $(jobs -p); do [ "$p" = "$MON" ] || wait "$p"; done; kill $MON 2>/dev/null
for i in 0 1 2 3; do python3 -I -c "
import json
j = json.load(open('runs/smoke-s64-$i/run.json'))
assert j.get('distill') == 'runs/teacher16' and j.get('f5_head') == 64 and j.get('holdout_randp'), ('recipe', j.get('distill'), j.get('f5_head'))
assert j.get('order_aux') and float(j.get('hist_mask', 0)) == 0.15 and not j.get('retrieve') and not j.get('ssl_causal'), ('arm', j.get('order_aux'), j.get('hist_mask'))
print('params', j.get('parameters'))" >> runs/smoke-s64-$i.log 2>&1 || { log "STOP: smoke $i failed / wrong arm (runs/smoke-s64-$i.log)"; fin; exit 1; }; done
p0=$(awk -F', ' '$1 == 0 {print $2}' runs/smoke-s64.mem | sort -n | tail -1); p1=$(awk -F', ' '$1 == 1 {print $2}' runs/smoke-s64.mem | sort -n | tail -1)
rm -rf runs/smoke-s64-*
seq0=0; seq1=0; [ "${p0:-99999}" -le 23800 ] || seq0=1; [ "${p1:-99999}" -le 23800 ] || seq1=1
log "smoke OK (peak GPU0 ${p0} MiB, GPU1 ${p1} MiB) -> GPU0 $( [ $seq0 = 1 ] && echo sequential || echo parallel ), GPU1 $( [ $seq1 = 1 ] && echo sequential || echo parallel )"
gpu_lane() { local a=$1 b=$2 sequential=$3
  if [ "$sequential" = 1 ]; then run $a; run $b; else run $a & sleep 60; run $b & wait; fi; }
gpu_lane 0 1 $seq0 & sleep 60; gpu_lane 2 3 $seq1 & wait
TRAINED=(); for i in 0 1 2 3; do r=${R[$i]}
  if [ -f runs/$r/test_scores_snap.npy ]; then TRAINED+=($r); else log "WARN: $r has no test snapshot ($(tail -1 runs/$r.log | cut -c1-120))"; fi
  log "$r: $(python3 -I -c "import json; j = json.load(open('runs/$r/run.json')); print('snap_val', round(j.get('snap_val', 0), 5), 'order_aux', j.get('order_aux'), 'hist_mask', j.get('hist_mask'), 'seed', j.get('seed'), 'holdout_feeds', j.get('holdout_feeds'))" 2>/dev/null || echo miss)"
done
sp() { CUDA_VISIBLE_DEVICES=$1 $PY -I $HV/hv_run.py patched scripts/rescore_nn.py --run runs/$2 --snap-states 6 --skip-test --heldout-randp runs/randp $SPL --out runs/$2-ho > runs/$2-ho.log 2>&1; }
sm() { CUDA_VISIBLE_DEVICES=$1 $PY -I $HV/hv_run.py patched $T/score_rulermask.py -- --run runs/$2 --snap-states 6 --skip-test --heldout-randp runs/randp $SPL --out runs/$2-hom > runs/$2-hom.log 2>&1; }
two() { local fn=$1; shift; while [ $# -gt 0 ]; do $fn 0 $1 & [ $# -gt 1 ] && $fn 1 $2 & wait; shift; [ $# -gt 0 ] && shift; done; }
two sp "${TRAINED[@]}"
OKP=""; for r in "${TRAINED[@]}"; do [ -f runs/$r-ho/run.json ] && OKP="$OKP $r" || log "WARN: no plain $r"; done
[ -n "$OKP" ] && { nice -n 19 env OMP_NUM_THREADS=2 $PY -I $EXP $OKP > runs/s64_export.log 2>&1 \
  && { log "plain export done ($OKP )"; for r in $OKP; do rm -rf runs/$r-ho; done; } || log "plain export FAILED ($(tail -1 runs/s64_export.log | cut -c1-150))"; }
two sm "${TRAINED[@]}"
OKM=""; for r in "${TRAINED[@]}"; do [ -f runs/$r-hom/run.json ] && OKM="$OKM $r" || log "WARN: no masked $r"; rm -f runs/$r/snap_states.pt; done
[ -n "$OKM" ] && { nice -n 19 env OMP_NUM_THREADS=2 $PY -I $T/export_ruler_cache_masked.py $OKM > runs/s64_export_masked.log 2>&1 \
  && { log "masked export done ($OKM )"; for r in $OKM; do rm -rf runs/$r-hom; done; } || log "masked export FAILED ($(tail -1 runs/s64_export_masked.log | cut -c1-150))"; }
log "free $(df -BM --output=avail /workspace | tail -1 | tr -dc 0-9) MB; ready for pull (${TRAINED[*]})"
t0=$(date +%s)
until [ -f runs/S64_PULLED ]; do [ $(( $(date +%s) - t0 )) -ge 5400 ] && { log "no S64_PULLED within 90 min -> release the box"; break; }; sleep 30; done
fin
