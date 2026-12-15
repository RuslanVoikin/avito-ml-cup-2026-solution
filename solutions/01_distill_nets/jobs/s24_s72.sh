#!/bin/bash
# s72 (24.11 ~23:55 MSK: 4 from-scratch models with a teammate's next-event task, ≈ $12; box: jobs/s24_s72.sh)
# Next-event task (the teammate's HN3) through the patch /workspace/agents/main/nx (nn_nx.py a3bc653c, train_nn_nx.py 22662b57, nx_run.py; unit smoke on
# real val feeds ALL PASS; checkpoints keep the original format -> rescoring with the original code).
#   nn-1201..1204: the production from-scratch recipe of s67 phase 2 (12 epochs, teacher16 KD 2, xfeat_f5n + f5 head, hold-out of the ruler
#   feeds) + NEXT_WEIGHT 0.3 / NEXT_SHARE 0.5 / NEXT_WINDOW 10.
#   runs/S72_GO holds "masks" (T masks too; control = s67's 921-924, seeds 3201-3204) or "plain" (control = 411-414, seeds 3101-3104), written
#   after reading s67 / s68 / s70 by the pre-registered rule (masks if 931-934 − 771-774 ≥ +0.0003 on the masked ruler's 17-19.09 and ≥ 0 on LMr).
#   Then the same reads as the controls: plain + masked ruler (--snap-states 6, export), lagged val (model.pt, hybrid), LM / LMr rulers (single).
# Waits for runs/S72_GO and for s71's GPU work; never next to other GPU jobs.
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "S72 $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
fin() { echo "S72 DONE" >> runs/s19_markers.log; }
freem() { df -BM --output=avail /workspace | tail -1 | tr -dc 0-9; }
PY=.venv/bin/python; NX=/workspace/agents/main/nx; T=/workspace/agents/research_1119/maskruler; EXP=/workspace/agents/main/export_ruler_cache.py
LM=/workspace/agents/main/lm
END=$(( $(date +%s) + 40 * 3600 ))
log "armed (pid $$): next-event bench nn-1201..1204 from scratch; waits for runs/S72_GO (masks | plain) and s71's GPU work"
until [ -f runs/S72_GO ] && grep -Eq "^S71 [0-9]{2}:[0-9]{2} free .*ready for pull \(|^S71 DONE" runs/s19_markers.log; do
  [ "$(date +%s)" -ge "$END" ] && { log "STOP: no S72_GO / s71 never finished"; fin; exit 1; }; sleep 60; done
MODE=$(tr -dc a-z < runs/S72_GO)
case $MODE in masks) TM="--i2v-age-mask 0.009,0.025,0.50,0.88 --i2v-hist-mask 0.657,0.688,0.757,0.842,0.918,1.0"; SEEDS=(3201 3202 3203 3204) ;;
              plain) TM=""; SEEDS=(3101 3102 3103 3104) ;;
              *) log "STOP: runs/S72_GO must hold masks or plain (got '$MODE')"; fin; exit 1 ;; esac
until ! pgrep -f "[s]cripts/(train|rescore)_nn.py|[t]rain_nn_hv.py|[t]rain_nn_valft.py|[t]rain_nn_nx.py|[s]core_rulermask|[h]v_run.py" > /dev/null; do sleep 30; done
log "GPUs free; mode $MODE"
[ "$(md5sum < $NX/nn_nx.py | cut -c1-8)" = a3bc653c ] && [ "$(md5sum < $NX/train_nn_nx.py | cut -c1-8)" = 22662b57 ] && [ "$(md5sum < src/avito/nn.py | cut -c1-8)" = 3dca47ad ] \
  || { log "STOP: patch / code md5"; fin; exit 1; }
for r in nn-1201 nn-1202 nn-1203 nn-1204; do [ -e runs/$r ] && { log "STOP: runs/$r exists"; fin; exit 1; }; done
free=$(freem); [ "${free:-0}" -ge 3000 ] || { log "STOP: only ${free} MB free"; fin; exit 1; }
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
SPL=$(for d in data/compact/train_*_*; do printf -- "--score-split %s " "$d"; done)
KD16="--distill runs/teacher16 --distill-form softmax --distill-weight 2.0"
KD12="--amp fp16 --ema 0.999 $KD16 --eval-every 8000 --epochs 12 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states"
COMMON="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --mask-aux 1.0 --hist-mask 0.15"
VN="--i2v-dir runs/multi_clean_tables --i2v-cos 64:192 --xfeat-dir /workspace/avito/xfeat_f5n --xfeat-host --stop-aux 0.3"
HD="--f5-head 64 --f5-head-in static"
HO="--holdout-randp runs/randp --holdout-thr 0.5"
R=(nn-1201 nn-1202 nn-1203 nn-1204); GPUS=(0 0 1 1)
run() { local i=$1
  CUDA_VISIBLE_DEVICES=${GPUS[$i]} NEXT_WEIGHT=0.3 NEXT_SHARE=0.5 NEXT_WINDOW=10 $PY -I $NX/nx_run.py patched $NX/train_nn_nx.py $ALL $KD12 $VN $HD $HO $TM \
    --cross-layers 4 --hist-layers 3 --d 192 $COMMON --seed "${SEEDS[$i]}" --out "runs/${R[$i]}" > "runs/${R[$i]}.log" 2>&1; }
log "training ${R[*]} (2 per GPU), seeds ${SEEDS[*]}"
run 0 & sleep 60; run 1 & sleep 60; run 2 & sleep 60; run 3 & wait
OK=""; for w in "${R[@]}"; do
  if [ -f runs/$w/val_scores_snap.npy ] && [ -f runs/$w/test_scores_snap.npy ]; then OK="$OK $w"
    log "$w: $($PY -I -c "import json; j = json.load(open('runs/$w/run.json')); print('snap_val', round(j.get('snap_val', 0), 5), 'next', j.get('next_weight'), 'age_mask', j.get('i2v_age_mask'), 'seed', j.get('seed'))" 2>/dev/null)"
  else log "WARN: $w did not finish ($(grep -m1 -i 'out of memory\|error' runs/$w.log | cut -c1-120) $(tail -1 runs/$w.log | cut -c1-100))"; fi; done
[ -n "$OK" ] || { log "no run finished"; fin; exit 1; }
s_plain() { CUDA_VISIBLE_DEVICES=$1 $PY -I scripts/rescore_nn.py --run runs/$2 --snap-states 6 --skip-test --heldout-randp runs/randp $SPL --out runs/$2-ho > runs/$2-ho.log 2>&1; }
s_mask() { CUDA_VISIBLE_DEVICES=$1 $PY -I $T/score_rulermask.py -- --run runs/$2 --snap-states 6 --skip-test --heldout-randp runs/randp $SPL --out runs/$2-hom > runs/$2-hom.log 2>&1; }
s_lag() { [ -f runs/lagval/HYBRID_OK ] || return 0; CUDA_VISIBLE_DEVICES=$1 $PY -I scripts/rescore_nn.py --run runs/$2 --skip-test --i2v-dir runs/lagval/tables --out runs/$2-vlag > runs/$2-vlag.log 2>&1; }
s_lm() { CUDA_VISIBLE_DEVICES=$1 $PY -I $LM/score_rulermask_lm.py --flags runs/lm_mask -- --run runs/$2 --skip-test --heldout-randp runs/randp $SPL --out runs/$2-holm > runs/$2-holm.log 2>&1; }
s_lmr() { [ -f runs/lm_mask_ruler/OK ] || return 0; CUDA_VISIBLE_DEVICES=$1 $PY -I $LM/score_rulermask_lm.py --flags runs/lm_mask_ruler -- --run runs/$2 --skip-test --heldout-randp runs/randp $SPL --out runs/$2-holmr > runs/$2-holmr.log 2>&1; }
two() { local fn=$1; shift; while [ $# -gt 0 ]; do $fn 0 $1 & [ $# -gt 1 ] && $fn 1 $2 & wait; shift; [ $# -gt 0 ] && shift; done; }
two s_plain $OK; ho=""; for w in $OK; do [ -f runs/$w-ho/run.json ] && ho="$ho $w"; done
[ -n "$ho" ] && { nice -n 19 env OMP_NUM_THREADS=2 $PY -I $EXP $ho > runs/s72_export.log 2>&1 && { log "plain export ($ho )"; for w in $ho; do rm -rf runs/$w-ho; done; } || log "plain export FAILED"; }
two s_mask $OK; hom=""; for w in $OK; do [ -f runs/$w-hom/run.json ] && hom="$hom $w"; done
[ -n "$hom" ] && { nice -n 19 env OMP_NUM_THREADS=2 $PY -I $T/export_ruler_cache_masked.py $hom > runs/s72_export_masked.log 2>&1 && { log "masked export ($hom )"; for w in $hom; do rm -rf runs/$w-hom; done; } || log "masked export FAILED"; }
two s_lag $OK
two s_lm $OK; lm=""; for w in $OK; do [ -f runs/$w-holm/run.json ] && lm="$lm $w"; done
[ -n "$lm" ] && { nice -n 19 env OMP_NUM_THREADS=2 $PY -I $LM/export_ruler_cache_lm.py $lm > runs/s72_export_lm.log 2>&1 && { log "LM export ($lm )"; for w in $lm; do rm -rf runs/$w-holm; done; } || log "LM export FAILED"; }
two s_lmr $OK; lmr=""; for w in $OK; do [ -f runs/$w-holmr/run.json ] && lmr="$lmr $w"; done
[ -n "$lmr" ] && { LM_FLAGS=/workspace/avito/runs/lm_mask_ruler LM_OUT=/workspace/agents/main/ruler_cache_lmr LM_SUFFIX=-holmr nice -n 19 env OMP_NUM_THREADS=2 \
    $PY -I $LM/export_ruler_cache_lm.py $lmr > runs/s72_export_lmr.log 2>&1 && { log "LMr export ($lmr )"; for w in $lmr; do rm -rf runs/$w-holmr; done; } || log "LMr export FAILED"; }
log "free $(freem) MB; ready for pull ($OK ; mode $MODE)"
t0=$(date +%s)
until [ -f runs/S72_PULLED ]; do [ $(( $(date +%s) - t0 )) -ge 3600 ] && { log "no S72_PULLED within 60 min -> release the box"; break; }; sleep 30; done
fin
