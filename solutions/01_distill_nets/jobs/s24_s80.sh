#!/bin/bash
# s80 (26.11; box: jobs/s24_s80.sh; NEEDS the user's GPU OK):
# FAST GATE for PLE (a teammate's PL1). CPU proxy 26.11 (listwise MLP on the 11 main-path numerics, train16 -> val): PLE − raw +0.0020 ±
# 0.0008, 4 / 4 seeds. Here: the PLE path (--ple-bins 16, zero-init tower) is ADDED to the trained bench 411..414 (last snapshot state)
# and learned in the standard 2-epoch polish (P4 recipe: teacher16 KD 2, lr 1e-4, EMA 0.999, seeds 3101-3104) = nn-1411..1414.
# Control = P4 nn-671..674 (same start, seeds and recipe, no PLE; the speed-flag code matches it on this recipe: s76 V0 vs V3 val ±1e-4).
# Read (local n134): family_read.py "PLEp=1411-1414:671-674". Gate: plain ruler >= +0.0003 (t >= 2) and val >= 0 -> the full
# from-scratch bench s78; else PLE is small for our net (a polish null does not fully close it).
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "S80 $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
fin() { echo "S80 DONE" >> runs/s19_markers.log; }
freem() { df -BM --output=avail /workspace | tail -1 | tr -dc 0-9; }
PY=.venv/bin/python; P=/workspace/agents/main/ple; T=/workspace/agents/research_1119/maskruler; EXP=/workspace/agents/main/export_ruler_cache.py
LM=/workspace/agents/main/lm
log "armed (pid $$): PLE polish gate nn-1411..1414 (411..414 last state + --ple-bins 16, P4 recipe) vs P4 671..674"
until ! pgrep -f "[s]cripts/(train|rescore)_nn.py|[t]rain_nn_[a-z]*.py|[s]core_rulermask|[a-z]*_run.py" > /dev/null; do sleep 30; done
log "GPUs free"
[ "$(md5sum < $P/out/nn_ple.py | cut -c1-8)" = 1f40a861 ] && [ "$(md5sum < $P/out/train_nn_ple.py | cut -c1-8)" = 86ddb9ff ] || { log "STOP: patch md5"; fin; exit 1; }
for r in nn-1411 nn-1412 nn-1413 nn-1414 s80-smoke; do [ -e runs/$r ] && { log "STOP: runs/$r exists"; fin; exit 1; }; done
free=$(freem); [ "${free:-0}" -ge 2000 ] || { log "STOP: only ${free} MB free"; fin; exit 1; }
for b in nn-411 nn-412 nn-413 nn-414; do
  [ -f runs/$b/snap_states.pt ] || { log "STOP: runs/$b/snap_states.pt missing"; fin; exit 1; }
  mkdir -p runs/$b-last && cp runs/$b/run.json runs/$b-last/run.json
  $PY -I -c "import torch; s = torch.load('runs/$b/snap_states.pt', map_location='cpu', weights_only=True); torch.save(s[-1], 'runs/$b-last/model.pt')" \
    > runs/$b-last/extract.log 2>&1 || { log "STOP: could not extract the last state of $b"; fin; exit 1; }
done
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
SPL=$(for d in data/compact/train_*_*; do printf -- "--score-split %s " "$d"; done)
BASE="--amp fp16 --ema 0.999 --eval-every 8000 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states --epochs 2 --lr 1e-4"
KD16="--distill runs/teacher16 --distill-form softmax --distill-weight 2.0"
COMMON="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --mask-aux 1.0 --hist-mask 0.15"
VN="--i2v-dir runs/multi_clean_tables --i2v-cos 64:192 --xfeat-dir /workspace/avito/xfeat_f5n --xfeat-host --stop-aux 0.3"
HD="--f5-head 64 --f5-head-in static"
HO="--holdout-randp runs/randp --holdout-thr 0.5"
declare -A SEED=([nn-411]=3101 [nn-412]=3102 [nn-413]=3103 [nn-414]=3104)
ft() { CUDA_VISIBLE_DEVICES=$1 $PY -I $P/ple_run.py patched $P/out/train_nn_ple.py $ALL $BASE $VN $HD $HO $COMMON $KD16 --ple-bins 16 $4 \
    --polish --init runs/$3-last --seed "${SEED[$3]}" --out "runs/$2" > "runs/$2.log" 2>&1; }
# smoke (<= 6 min, default speed flags incl. compile): ple_fit + init without the PLE tensors + first chunk; no first chunk -> --no-compile
CUDA_VISIBLE_DEVICES=0 timeout 360 $PY -I $P/ple_run.py patched $P/out/train_nn_ple.py $ALL $BASE $VN $HD $HO $COMMON $KD16 --ple-bins 16 \
  --polish --init runs/nn-411-last --seed 3101 --out runs/s80-smoke > runs/s80-smoke.log 2>&1  # python directly under timeout (no orphan)
SPEED=""; grep -q '"chunk_steps"' runs/s80-smoke.log || SPEED="--no-compile"
log "smoke: ple_fit $(grep -c '"ple_fit"' runs/s80-smoke.log), init_without_ple $(grep -c '"init_without_ple"' runs/s80-smoke.log), first chunk $(grep -c '"chunk_steps"' runs/s80-smoke.log) -> extra '${SPEED}'"
grep -q '"init_without_ple"' runs/s80-smoke.log && grep -q '"ple_fit"' runs/s80-smoke.log || { log "STOP: smoke failed ($(grep -m1 -E 'Error|error' runs/s80-smoke.log | cut -c1-140))"; fin; exit 1; }
rm -rf runs/s80-smoke
log "PLE polish: nn-1411 nn-1412 (GPU 0) nn-1413 nn-1414 (GPU 1) $SPEED"
ft 0 nn-1411 nn-411 "$SPEED" & sleep 60; ft 0 nn-1412 nn-412 "$SPEED" & sleep 60; ft 1 nn-1413 nn-413 "$SPEED" & sleep 60; ft 1 nn-1414 nn-414 "$SPEED" & wait
rm -rf runs/nn-411-last runs/nn-412-last runs/nn-413-last runs/nn-414-last
OK=""; for w in nn-1411 nn-1412 nn-1413 nn-1414; do
  if [ -f runs/$w/val_scores_snap.npy ] && [ -f runs/$w/test_scores_snap.npy ]; then OK="$OK $w"
    log "$w: $($PY -I -c "import json; j = json.load(open('runs/$w/run.json')); print('snap_val', round(j.get('snap_val', 0), 5), 'ple', j.get('ple_bins'), 'seed', j.get('seed'), 'min', round(j.get('minutes', 0)))" 2>/dev/null)"
  else log "WARN: $w did not finish ($(grep -m1 -i 'out of memory\|error' runs/$w.log | cut -c1-120) $(tail -1 runs/$w.log | cut -c1-100))"; fi; done
[ -n "$OK" ] || { log "no run finished"; fin; exit 1; }
PR="$PY -I $P/ple_run.py patched"
s_plain() { CUDA_VISIBLE_DEVICES=$1 $PR scripts/rescore_nn.py --run runs/$2 --snap-states 6 --skip-test --heldout-randp runs/randp $SPL --out runs/$2-ho > runs/$2-ho.log 2>&1; }
s_mask() { CUDA_VISIBLE_DEVICES=$1 $PR $T/score_rulermask.py -- --run runs/$2 --snap-states 6 --skip-test --heldout-randp runs/randp $SPL --out runs/$2-hom > runs/$2-hom.log 2>&1; }
s_lag() { [ -f runs/lagval/HYBRID_OK ] || return 0; CUDA_VISIBLE_DEVICES=$1 $PR scripts/rescore_nn.py --run runs/$2 --skip-test --i2v-dir runs/lagval/tables --out runs/$2-vlag > runs/$2-vlag.log 2>&1; }
s_lmr() { [ -f runs/lm_mask_ruler/OK ] || return 0; CUDA_VISIBLE_DEVICES=$1 $PR $LM/score_rulermask_lm.py --flags runs/lm_mask_ruler -- --run runs/$2 --skip-test --heldout-randp runs/randp $SPL --out runs/$2-holmr > runs/$2-holmr.log 2>&1; }
two() { local fn=$1; shift; while [ $# -gt 0 ]; do $fn 0 $1 & [ $# -gt 1 ] && $fn 1 $2 & wait; shift; [ $# -gt 0 ] && shift; done; }
two s_plain $OK; ho=""; for w in $OK; do [ -f runs/$w-ho/run.json ] && ho="$ho $w"; done
[ -n "$ho" ] && { nice -n 19 env OMP_NUM_THREADS=2 $PY -I $EXP $ho > runs/s80_export.log 2>&1 && { log "plain export ($ho )"; for w in $ho; do rm -rf runs/$w-ho; done; } || log "plain export FAILED"; }
two s_mask $OK; hom=""; for w in $OK; do [ -f runs/$w-hom/run.json ] && hom="$hom $w"; done
[ -n "$hom" ] && { nice -n 19 env OMP_NUM_THREADS=2 $PY -I $T/export_ruler_cache_masked.py $hom > runs/s80_export_masked.log 2>&1 && { log "masked export ($hom )"; for w in $hom; do rm -rf runs/$w-hom; done; } || log "masked export FAILED"; }
for w in $OK; do rm -f runs/$w/snap_states.pt; done
two s_lag $OK
two s_lmr $OK; lmr=""; for w in $OK; do [ -f runs/$w-holmr/run.json ] && lmr="$lmr $w"; done
[ -n "$lmr" ] && { LM_FLAGS=/workspace/avito/runs/lm_mask_ruler LM_OUT=/workspace/agents/main/ruler_cache_lmr LM_SUFFIX=-holmr nice -n 19 env OMP_NUM_THREADS=2 \
    $PY -I $LM/export_ruler_cache_lm.py $lmr > runs/s80_export_lmr.log 2>&1 && { log "LMr export ($lmr )"; for w in $lmr; do rm -rf runs/$w-holmr; done; } || log "LMr export FAILED"; }
log "free $(freem) MB; ready for pull ($OK )"
t0=$(date +%s)
until [ -f runs/S80_PULLED ]; do [ $(( $(date +%s) - t0 )) -ge 3600 ] && { log "no S80_PULLED within 60 min"; break; }; sleep 30; done
fin
