#!/bin/bash
# s57 DRAFT (23.11 ~10:40 MSK; NOT ARMED — needs the s56 verdict GO): causal-SSL CONFIRMATION.
# Why: s52 nn-534 (--hist-mask 0 --ssl-causal 1, twin of 414) = +0.00123 ± 0.00040 on the plain ruler (log-rank t 2.94; one pair; val −0.0002).
#   With --mask-separate the ranking path never saw the masked history, so the arm = "next-event InfoNCE INSTEAD OF masked-item InfoNCE"
#   (same number of history passes): the SSL objective is the only change.
# Runs (hold-out twins of the S31 hold-out family, the s52 recipe, 12 epochs, teacher16 KD):
#   nn-541 (3101, twin 411), nn-542 (3102, twin 412), nn-543 (3103, twin 413): --hist-mask 0 --ssl-causal 1   -> 4 CS pairs with nn-534
#   nn-544 (3104, twin 414): --hist-mask 0 --ssl-causal 3 (next 3 events)                                    -> K=3 vs K=1 (nn-534, same seed)
# Read (local n111, pre-registered): CS CONFIRMED if the 4 pairs pooled (541-543 snap-6 + 534) on the plain ruler >= +0.0006 with log-rank
#   t >= 3, masked ruler (541-543) >= 0, val pooled >= −0.0004 -> roll out (S31 slot first, one night, then a public check);
#   REJECTED if pooled plain <= +0.0002; otherwise no evidence. K=3 adopted for the rollout only if 544 − 534 >= +0.0004 (plain) and masked >= 0.
# Memory: two runs per GPU (s52: CS + AE peaked 23753 MiB); if a GPU's smoke pair peaks above 23800 MiB its two runs go one after the other
#   (no run is dropped; the night is then ≈ 4 h longer).
# Disk: 4 × 321 MB + rescoring dirs ≈ 2 GB peak; snapshot states and -ho / -hom are removed right after a successful export.
# Cost ≈ 8.5 h training + ≈ 0.6 h rescoring ≈ 9 h × $1.196 ≈ $11 (≈ $16 if one GPU runs sequentially).
# Chain (re-armed 23.11 ~12:00 MSK after s56 = GO and a top-up for 'polish now, s57 overnight'): waits for "S59 DONE" (deadline 24.11 03:00 UTC; re-chained after the s59 polish-variant bench).
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "S57 $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
fin() { echo "S57 DONE" >> runs/s19_markers.log; }
PY=.venv/bin/python
T=/workspace/agents/research_1119/maskruler; EXP=/workspace/agents/main/export_ruler_cache.py
P=/workspace/agents/main/search_1121; NN_ORIG=3dca47ad; TR_ORIG=85b890df; NN_NEW=366c2593; TR_NEW=cb88186f
R=(nn-541 nn-542 nn-543 nn-544); SEEDS=(3101 3102 3103 3104); GPUS=(0 0 1 1)
ARMS=("--hist-mask 0 --ssl-causal 1" "--hist-mask 0 --ssl-causal 1" "--hist-mask 0 --ssl-causal 1" "--hist-mask 0 --ssl-causal 3")
log "armed (pid $$): causal-SSL confirmation (541-543 K=1 twins of 411-413, 544 K=3 twin of 414), chained after S59 (polish variants)"
END=$(date -d "2026-11-24 03:00 UTC" +%s)
until grep -q "^S59 DONE" runs/s19_markers.log; do [ "$(date +%s)" -ge "$END" ] && { log "STOP: S59 never finished"; fin; exit 1; }; sleep 60; done
until ! pgrep -f "[s]cripts/(train|rescore)_nn.py|[s]core_rulermask" > /dev/null; do sleep 30; done
log "S59 done, GPUs free"
for r in "${R[@]}"; do [ -e runs/$r ] && { log "STOP: runs/$r exists"; fin; exit 1; }; done
[ "$(ls runs/randp/train_*_randp.npy 2>/dev/null | wc -l)" = 8 ] || { log "STOP: runs/randp incomplete"; fin; exit 1; }
[ "$(ls runs/teacher16/train_*_scores.npy 2>/dev/null | wc -l)" = 8 ] || { log "STOP: runs/teacher16 incomplete"; fin; exit 1; }
[ "$(ls /workspace/avito/xfeat_f5n/*_x.npy 2>/dev/null | wc -l)" = 10 ] || { log "STOP: xfeat_f5n incomplete"; fin; exit 1; }
[ -d runs/multi_clean_tables ] || { log "STOP: tables missing"; fin; exit 1; }
free=$(df -BM --output=avail /workspace | tail -1 | tr -dc 0-9); [ "${free:-0}" -ge 2300 ] || { log "STOP: only ${free} MB free (need 2300)"; fin; exit 1; }
# ---- deploy the search patch (md5-checked; originals kept); restored on any exit
[ "$(md5sum < src/avito/nn.py | cut -c1-8)" = $NN_ORIG ] && [ "$(md5sum < scripts/train_nn.py | cut -c1-8)" = $TR_ORIG ] || { log "STOP: unexpected code md5"; fin; exit 1; }
[ "$(md5sum < $P/nn_search.py | cut -c1-8)" = $NN_NEW ] && [ "$(md5sum < $P/train_nn_search.py | cut -c1-8)" = $TR_NEW ] \
  && [ "$(md5sum < $P/orig_nn_$NN_ORIG.py | cut -c1-8)" = $NN_ORIG ] && [ "$(md5sum < $P/orig_train_nn_$TR_ORIG.py | cut -c1-8)" = $TR_ORIG ] \
  || { log "STOP: patch / backup md5 wrong"; fin; exit 1; }
restore() { cp $P/orig_nn_$NN_ORIG.py src/avito/nn.py && cp $P/orig_train_nn_$TR_ORIG.py scripts/train_nn.py \
  && log "original code restored (nn $(md5sum < src/avito/nn.py | cut -c1-8), train_nn $(md5sum < scripts/train_nn.py | cut -c1-8))"; }
cp $P/nn_search.py src/avito/nn.py && cp $P/train_nn_search.py scripts/train_nn.py && trap restore EXIT
log "patch deployed: nn $(md5sum < src/avito/nn.py | cut -c1-8), train_nn $(md5sum < scripts/train_nn.py | cut -c1-8)"
grep -q -- "--ssl-causal" scripts/train_nn.py && grep -q -- "--holdout-randp" scripts/train_nn.py || { log "STOP: code check failed"; fin; exit 1; }
TRAIN=$(ls -d data/compact/train_*_* | tr '\n' ' '); ALL=$(for d in $TRAIN; do printf -- "--train %s " "$d"; done)
SPL=$(for d in $TRAIN; do printf -- "--score-split %s " "$d"; done)
KD() { echo "--amp fp16 --ema 0.999 --distill runs/$1 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 12 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states"; }
COMMON="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --mask-aux 1.0"
VN="--i2v-dir runs/multi_clean_tables --i2v-cos 64:192 --xfeat-dir /workspace/avito/xfeat_f5n --xfeat-host --stop-aux 0.3"
HD="--f5-head 64 --f5-head-in static"
HO="--holdout-randp runs/randp --holdout-thr 0.5"
run() { local i=$1
  CUDA_VISIBLE_DEVICES=${GPUS[$i]} $PY -I scripts/train_nn.py $ALL $(KD teacher16) $VN $HD $HO ${ARMS[$i]} --cross-layers 4 --hist-layers 3 --d 192 $COMMON \
    --seed "${SEEDS[$i]}" --out "runs/${R[$i]}" > "runs/${R[$i]}.log" 2>&1; }
# ---- CUDA smoke: both pairs at once (3 min), peak memory per GPU, recipe asserts
K16S="$(KD teacher16)"; K16S="${K16S/--eval-every 8000/--eval-every 300}"; rm -rf runs/smoke-s57-*
( nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -l 5 > runs/smoke-s57.mem ) & MON=$!
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=${GPUS[$i]} timeout 1800 $PY -I scripts/train_nn.py --train data/compact/train_000_063 $K16S $VN $HD $HO ${ARMS[$i]} \
    --max-minutes 3 --cross-layers 4 --hist-layers 3 --d 192 $COMMON --seed 1 --out runs/smoke-s57-$i > runs/smoke-s57-$i.log 2>&1 &
done
for p in $(jobs -p); do [ "$p" = "$MON" ] || wait "$p"; done; kill $MON 2>/dev/null
for i in 0 1 2 3; do python3 -I -c "
import json, sys
j = json.load(open('runs/smoke-s57-$i/run.json')); k = int(sys.argv[1])
assert j.get('distill') == 'runs/teacher16' and j.get('f5_head') == 64 and j.get('holdout_randp'), ('recipe', j.get('distill'), j.get('f5_head'))
assert j.get('ssl_causal') == k and float(j.get('hist_mask', 1)) == 0.0 and not j.get('attn_embed') and not j.get('cold_adapter'), ('arm', j.get('ssl_causal'), j.get('hist_mask'))
print('params', j.get('parameters'))" "$( [ $i = 3 ] && echo 3 || echo 1 )" >> runs/smoke-s57-$i.log 2>&1 || { log "STOP: smoke $i failed / wrong arm (runs/smoke-s57-$i.log)"; fin; exit 1; }; done
p0=$(awk -F', ' '$1 == 0 {print $2}' runs/smoke-s57.mem | sort -n | tail -1); p1=$(awk -F', ' '$1 == 1 {print $2}' runs/smoke-s57.mem | sort -n | tail -1)
rm -rf runs/smoke-s57-*
seq0=0; seq1=0; [ "${p0:-99999}" -le 23800 ] || seq0=1; [ "${p1:-99999}" -le 23800 ] || seq1=1
log "smoke OK (peak GPU0 ${p0} MiB, GPU1 ${p1} MiB) -> GPU0 $( [ $seq0 = 1 ] && echo sequential || echo parallel ), GPU1 $( [ $seq1 = 1 ] && echo sequential || echo parallel )"
gpu_lane() { local a=$1 b=$2 sequential=$3
  if [ "$sequential" = 1 ]; then run $a; run $b; else run $a & sleep 60; run $b & wait; fi; }
gpu_lane 0 1 $seq0 & sleep 60; gpu_lane 2 3 $seq1 & wait
TRAINED=(); for i in 0 1 2 3; do r=${R[$i]}
  if [ -f runs/$r/test_scores_snap.npy ]; then TRAINED+=($r); else log "WARN: $r has no test snapshot ($(tail -1 runs/$r.log | cut -c1-120))"; fi
  log "$r: $(python3 -I -c "import json; j = json.load(open('runs/$r/run.json')); print('snap_val', round(j.get('snap_val', 0), 5), 'ssl_causal', j.get('ssl_causal'), 'hist_mask', j.get('hist_mask'), 'seed', j.get('seed'), 'holdout_feeds', j.get('holdout_feeds'))" 2>/dev/null || echo miss)"
done
sp() { CUDA_VISIBLE_DEVICES=$1 $PY -I scripts/rescore_nn.py --run runs/$2 --snap-states 6 --skip-test --heldout-randp runs/randp $SPL --out runs/$2-ho > runs/$2-ho.log 2>&1; }
sm() { CUDA_VISIBLE_DEVICES=$1 $PY -I $T/score_rulermask.py -- --run runs/$2 --snap-states 6 --skip-test --heldout-randp runs/randp $SPL --out runs/$2-hom > runs/$2-hom.log 2>&1; }
two() { local fn=$1; shift; while [ $# -gt 0 ]; do $fn 0 $1 & [ $# -gt 1 ] && $fn 1 $2 & wait; shift; [ $# -gt 0 ] && shift; done; }
two sp "${TRAINED[@]}"
OKP=""; for r in "${TRAINED[@]}"; do [ -f runs/$r-ho/run.json ] && OKP="$OKP $r" || log "WARN: no plain $r"; done
[ -n "$OKP" ] && { nice -n 19 env OMP_NUM_THREADS=2 $PY -I $EXP $OKP > runs/s57_export.log 2>&1 \
  && { log "plain export done ($OKP )"; for r in $OKP; do rm -rf runs/$r-ho; done; } || log "plain export FAILED ($(tail -1 runs/s57_export.log | cut -c1-150))"; }
two sm "${TRAINED[@]}"
restore && trap - EXIT
OKM=""; for r in "${TRAINED[@]}"; do [ -f runs/$r-hom/run.json ] && OKM="$OKM $r" || log "WARN: no masked $r"; rm -f runs/$r/snap_states.pt; done
[ -n "$OKM" ] && { nice -n 19 env OMP_NUM_THREADS=2 $PY -I $T/export_ruler_cache_masked.py $OKM > runs/s57_export_masked.log 2>&1 \
  && { log "masked export done ($OKM )"; for r in $OKM; do rm -rf runs/$r-hom; done; } || log "masked export FAILED ($(tail -1 runs/s57_export_masked.log | cut -c1-150))"; }
log "free $(df -BM --output=avail /workspace | tail -1 | tr -dc 0-9) MB; ready for pull (${TRAINED[*]})"
t0=$(date +%s)
until [ -f runs/S57_PULLED ]; do [ $(( $(date +%s) - t0 )) -ge 5400 ] && { log "no S57_PULLED within 90 min -> release the box"; break; }; sleep 30; done
fin
