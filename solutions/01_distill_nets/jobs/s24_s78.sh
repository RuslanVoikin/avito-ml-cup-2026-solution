#!/bin/bash
# s78 (26.11; box: jobs/s24_s78.sh; NEEDS the user's GPU OK):
# A teammate's PL1 on our net — piecewise-linear (quantile) embeddings of the main-path numeric inputs (--ple-bins 16, patch
# /workspace/agents/main/ple: out/nn_ple.py 1f40a861 + out/train_nn_ple.py 86ddb9ff, built from nn.py 4108573f / train_nn.py d9dc7c8f,
# speed flags pack-history / prefetch / compile ON by default there). From scratch, hold-out twins of the bench 411..414 (same recipe,
# seeds 3101-3104; PLE tower zero-init on a forked RNG -> same init and RNG stream as the twins) = nn-1401..1404.
# Read (local n132): family_read.py "PLE=1401-1404:411-414"; rule as for every bench: ADOPT if plain ruler >= +0.0005 with log-rank t >= 3,
# masked >= 0, val >= 0. Every scorer runs through ple_run.py (the production nn.py does not know ple_bins).
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "S78 $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
fin() { echo "S78 DONE" >> runs/s19_markers.log; }
freem() { df -BM --output=avail /workspace | tail -1 | tr -dc 0-9; }
PY=.venv/bin/python; P=/workspace/agents/main/ple; T=/workspace/agents/research_1119/maskruler; EXP=/workspace/agents/main/export_ruler_cache.py
LM=/workspace/agents/main/lm
log "armed (pid $$): PLE bench nn-1401..1404 from scratch (twins of 411..414, --ple-bins 16)"
MARK0=$(wc -l < runs/s19_markers.log)  # S78_AFTER=S79: wait for that job's pull point / DONE written AFTER this launch (stale markers ignored)
if [ -n "${S78_AFTER:-}" ]; then
  until tail -n +$((MARK0 + 1)) runs/s19_markers.log | grep -Eq "^${S78_AFTER} [0-9]{2}:[0-9]{2} free .*ready for pull \(|^${S78_AFTER} DONE"; do sleep 60; done
  log "after ${S78_AFTER}"
fi
until ! pgrep -f "[s]cripts/(train|rescore)_nn.py|[t]rain_nn_[a-z]*.py|[s]core_rulermask|[a-z]*_run.py" > /dev/null; do sleep 30; done
log "GPUs free"
[ "$(md5sum < $P/out/nn_ple.py | cut -c1-8)" = 1f40a861 ] && [ "$(md5sum < $P/out/train_nn_ple.py | cut -c1-8)" = 86ddb9ff ] || { log "STOP: patch md5"; fin; exit 1; }
for r in nn-1401 nn-1402 nn-1403 nn-1404 s78-smoke; do [ -e runs/$r ] && { log "STOP: runs/$r exists"; fin; exit 1; }; done
free=$(freem); [ "${free:-0}" -ge 3000 ] || { log "STOP: only ${free} MB free"; fin; exit 1; }
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
SPL=$(for d in data/compact/train_*_*; do printf -- "--score-split %s " "$d"; done)
KD16="--distill runs/teacher16 --distill-form softmax --distill-weight 2.0"
KD12="--amp fp16 --ema 0.999 $KD16 --eval-every 8000 --epochs 12 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states"
COMMON="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --mask-aux 1.0 --hist-mask 0.15"
VN="--i2v-dir runs/multi_clean_tables --i2v-cos 64:192 --xfeat-dir /workspace/avito/xfeat_f5n --xfeat-host --stop-aux 0.3"
HD="--f5-head 64 --f5-head-in static"
HO="--holdout-randp runs/randp --holdout-thr 0.5"
ARCH="--cross-layers 4 --hist-layers 3 --d 192"
# smoke: one run for <= 8 min with the default speed flags (compile included); no first-chunk line -> the bench runs with --no-compile
CUDA_VISIBLE_DEVICES=0 timeout 480 $PY -I $P/ple_run.py patched $P/out/train_nn_ple.py $ALL $KD12 $VN $HD $HO $ARCH $COMMON --ple-bins 16 --seed 3101 \
  --out runs/s78-smoke > runs/s78-smoke.log 2>&1
SPEED=""; grep -q '"chunk_steps"' runs/s78-smoke.log || SPEED="--no-compile"
log "smoke: ple_fit $(grep -c '"ple_fit"' runs/s78-smoke.log), first chunk $(grep -c '"chunk_steps"' runs/s78-smoke.log), $(grep -m1 -o '"train_s": [0-9.]*' runs/s78-smoke.log) -> extra flags '${SPEED}'"
grep -q '"ple_fit"' runs/s78-smoke.log || { log "STOP: smoke failed ($(grep -m1 -E 'Error|error' runs/s78-smoke.log | cut -c1-140))"; fin; exit 1; }
rm -rf runs/s78-smoke
R=(nn-1401 nn-1402 nn-1403 nn-1404); SEEDS=(3101 3102 3103 3104); GPUS=(0 0 1 1)
run() { local i=$1
  CUDA_VISIBLE_DEVICES=${GPUS[$i]} $PY -I $P/ple_run.py patched $P/out/train_nn_ple.py $ALL $KD12 $VN $HD $HO $ARCH $COMMON --ple-bins 16 $SPEED \
    --seed "${SEEDS[$i]}" --out "runs/${R[$i]}" > "runs/${R[$i]}.log" 2>&1; }
log "training ${R[*]} (2 per GPU), seeds ${SEEDS[*]} $SPEED"
run 0 & sleep 60; run 1 & sleep 60; run 2 & sleep 60; run 3 & wait
OK=""; for w in "${R[@]}"; do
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
[ -n "$ho" ] && { nice -n 19 env OMP_NUM_THREADS=2 $PY -I $EXP $ho > runs/s78_export.log 2>&1 && { log "plain export ($ho )"; for w in $ho; do rm -rf runs/$w-ho; done; } || log "plain export FAILED"; }
two s_mask $OK; hom=""; for w in $OK; do [ -f runs/$w-hom/run.json ] && hom="$hom $w"; done
[ -n "$hom" ] && { nice -n 19 env OMP_NUM_THREADS=2 $PY -I $T/export_ruler_cache_masked.py $hom > runs/s78_export_masked.log 2>&1 && { log "masked export ($hom )"; for w in $hom; do rm -rf runs/$w-hom; done; } || log "masked export FAILED"; }
for w in $OK; do rm -f runs/$w/snap_states.pt; done
two s_lag $OK
two s_lmr $OK; lmr=""; for w in $OK; do [ -f runs/$w-holmr/run.json ] && lmr="$lmr $w"; done
[ -n "$lmr" ] && { LM_FLAGS=/workspace/avito/runs/lm_mask_ruler LM_OUT=/workspace/agents/main/ruler_cache_lmr LM_SUFFIX=-holmr nice -n 19 env OMP_NUM_THREADS=2 \
    $PY -I $LM/export_ruler_cache_lm.py $lmr > runs/s78_export_lmr.log 2>&1 && { log "LMr export ($lmr )"; for w in $lmr; do rm -rf runs/$w-holmr; done; } || log "LMr export FAILED"; }
log "free $(freem) MB; ready for pull ($OK )"
t0=$(date +%s)
until [ -f runs/S78_PULLED ]; do [ $(( $(date +%s) - t0 )) -ge 3600 ] && { log "no S78_PULLED within 60 min"; break; }; sleep 30; done
fin
