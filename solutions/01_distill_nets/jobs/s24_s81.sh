#!/bin/bash
# s81 (27.11 ~09:10 MSK; box: jobs/s24_s81.sh): causal-SSL CONFIRMATION = the s57
# design (armed three times on 23.11, always stopped before any GPU work) on the fast code.
# Why: s52 nn-534 (--hist-mask 0 --ssl-causal 1, twin of 414) = plain ruler +0.00123 ± 0.00040 (log-rank t 2.94; one pair), masked
#   (s56, model.pt) +0.0006, val −0.0002 ± 0.0008. The arm differs from its twin ONLY in the SSL objective (next-event InfoNCE instead of
#   masked-item InfoNCE; --mask-separate: the ranking path never saw the masked history).
# Code: patch /workspace/agents/main/cs (local jobs/box/cs: make_cs.py -> out/nn_cs.py efa9aa6d + out/train_nn_cs.py 835b556e, built from
#   nn.py 4108573f / train_nn.py d9dc7c8f with the speed flags pack-history / prefetch / compile ON by default; CPU smoke smoke_cs.py ALL
#   PASS: same init / RNG stream as the twins, ranking path untouched, causality, padding, pack-history, save / load). Every trainer and
#   scorer runs through cs_run.py (the box's production nn.py does not know ssl_causal).
# Runs (hold-out twins of the bench 411..414: same recipe, seeds 3101-3104, 12 epochs, teacher16 KD, ruler hold-out):
#   nn-1501 (3101, twin 411), nn-1502 (3102, twin 412), nn-1503 (3103, twin 413): --hist-mask 0 --ssl-causal 1  -> 4 CS pairs with nn-534
#   nn-1504 (3104, twin 414): --hist-mask 0 --ssl-causal 3 (next 3 events)                                     -> K=3 vs K=1 (nn-534)
# Read (pre-registered on 23.11, unchanged): CONFIRMED if the 4 K=1 pairs pooled on the plain ruler >= +0.0006 with log-rank t >= 3,
#   masked >= 0, val pooled >= −0.0004 -> rollout (S31 slot first, then a public check); REJECTED if pooled plain <= +0.0002; otherwise
#   no evidence (closed). K=3 adopted only if 1504 − 534 >= +0.0004 (plain) and masked >= 0.
# Memory: 2 runs per GPU; if a GPU's smoke pair peaks above 23800 MiB its two runs go one after the other (none is dropped).
# Cost ≈ 5.5-6 h training + ≈ 0.6 h rulers ≈ 6.5 h × $1.23 ≈ $8 (≈ 8.5 h if compile fails and the bench falls back to --no-compile).
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "S81 $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
fin() { echo "S81 DONE" >> runs/s19_markers.log; }
freem() { df -BM --output=avail /workspace | tail -1 | tr -dc 0-9; }
PY=.venv/bin/python; P=/workspace/agents/main/cs; T=/workspace/agents/research_1119/maskruler; EXP=/workspace/agents/main/export_ruler_cache.py
LM=/workspace/agents/main/lm
R=(nn-1501 nn-1502 nn-1503 nn-1504); SEEDS=(3101 3102 3103 3104); GPUS=(0 0 1 1)
ARMS=("--hist-mask 0 --ssl-causal 1" "--hist-mask 0 --ssl-causal 1" "--hist-mask 0 --ssl-causal 1" "--hist-mask 0 --ssl-causal 3")
log "armed (pid $$): causal-SSL confirmation nn-1501..1503 (K=1, twins of 411..413) + nn-1504 (K=3, twin of 414), after ${S81_AFTER:-nothing}"
MARK0=$(wc -l < runs/s19_markers.log)  # S81_AFTER=H4: that wave's pull point / DONE written AFTER this launch (stale markers ignored)
if [ -n "${S81_AFTER:-}" ]; then
  END=$(( $(date +%s) + 6 * 3600 ))
  until tail -n +$((MARK0 + 1)) runs/s19_markers.log | grep -Eq "^${S81_AFTER} [0-9]{2}:[0-9]{2} export: .*ready for pull|^${S81_AFTER} DONE"; do
    [ "$(date +%s)" -ge "$END" ] && { log "STOP: ${S81_AFTER} never finished"; fin; exit 1; }; sleep 60; done
  log "after ${S81_AFTER}"
fi
until ! pgrep -f "[0]4_train_member.py|[0]5_build_teacher.py|[s]cripts/(train|rescore)_nn.py|[t]rain_nn_[a-z]*.py|[s]core_rulermask|[a-z]*_run.py" > /dev/null; do sleep 30; done
log "GPUs free"
[ "$(md5sum < $P/out/nn_cs.py | cut -c1-8)" = efa9aa6d ] && [ "$(md5sum < $P/out/train_nn_cs.py | cut -c1-8)" = 835b556e ] || { log "STOP: patch md5"; fin; exit 1; }
for r in "${R[@]}" s81-smoke-0 s81-smoke-1 s81-smoke-2 s81-smoke-3; do [ -e runs/$r ] && { log "STOP: runs/$r exists"; fin; exit 1; }; done
[ "$(ls runs/randp/train_*_randp.npy 2>/dev/null | wc -l)" = 8 ] || { log "STOP: runs/randp incomplete"; fin; exit 1; }
[ "$(ls runs/teacher16/train_*_scores.npy 2>/dev/null | wc -l)" = 8 ] || { log "STOP: runs/teacher16 incomplete"; fin; exit 1; }
free=$(freem); [ "${free:-0}" -ge 3000 ] || { log "STOP: only ${free} MB free"; fin; exit 1; }
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
SPL=$(for d in data/compact/train_*_*; do printf -- "--score-split %s " "$d"; done)
KD16="--distill runs/teacher16 --distill-form softmax --distill-weight 2.0"
KD12="--amp fp16 --ema 0.999 $KD16 --eval-every 8000 --epochs 12 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states"
COMMON="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --mask-aux 1.0"   # --hist-mask is in ARMS
VN="--i2v-dir runs/multi_clean_tables --i2v-cos 64:192 --xfeat-dir /workspace/avito/xfeat_f5n --xfeat-host --stop-aux 0.3"
HD="--f5-head 64 --f5-head-in static"
HO="--holdout-randp runs/randp --holdout-thr 0.5"
ARCH="--cross-layers 4 --hist-layers 3 --d 192"
TRN="$PY -I $P/cs_run.py patched $P/out/train_nn_cs.py"
# ---- GPU smoke: all four arms at once (2 per GPU, as in the bench) for <= 10 min each; peak memory per GPU; the causal loss must reach
# the training loss at step 0 ("ssl_causal_first", printed after the first compiled forward / backward) and no run may crash.
# A run passes when it printed the first causal loss and was still training when the 10-min timeout stopped it (exit 124); an
# out-of-memory crash puts its GPU's two bench runs one after the other instead of failing the bench.
smoke() { local extra=$1 i p0 p1 MON rc; rm -rf runs/s81-smoke-0 runs/s81-smoke-1 runs/s81-smoke-2 runs/s81-smoke-3
  ( nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -l 5 > runs/s81-smoke.mem ) & MON=$!
  for i in 0 1 2 3; do
    ( CUDA_VISIBLE_DEVICES=${GPUS[$i]} timeout 600 $TRN $ALL $KD12 $VN $HD $HO $ARCH $COMMON ${ARMS[$i]} $extra --seed ${SEEDS[$i]} \
        --out runs/s81-smoke-$i > runs/s81-smoke-$i.log 2>&1; echo $? > runs/s81-smoke-$i.rc ) &
    sleep 20
  done
  for p in $(jobs -p); do [ "$p" = "$MON" ] || wait "$p"; done; kill $MON 2>/dev/null
  SMOKE_OK=1; OOM0=0; OOM1=0
  for i in 0 1 2 3; do
    rc=$(cat runs/s81-smoke-$i.rc 2>/dev/null)
    if grep -q -i "out of memory" runs/s81-smoke-$i.log; then [ ${GPUS[$i]} = 0 ] && OOM0=1 || OOM1=1
    elif ! grep -q '"ssl_causal_first"' runs/s81-smoke-$i.log || [ "$rc" != 124 ]; then SMOKE_OK=0; fi
  done
  p0=$(awk -F', ' '$1 == 0 {print $2}' runs/s81-smoke.mem | sort -n | tail -1); p1=$(awk -F', ' '$1 == 1 {print $2}' runs/s81-smoke.mem | sort -n | tail -1)
  PEAK0=${p0:-99999}; PEAK1=${p1:-99999}
  log "smoke '${extra}': ok ${SMOKE_OK} (exit codes $(cat runs/s81-smoke-?.rc 2>/dev/null | tr '\n' ' '); OOM GPU0 ${OOM0} GPU1 ${OOM1}), first causal losses $(grep -h -o '"ssl_causal_first": [0-9.]*' runs/s81-smoke-*.log | tr -dc '0-9. \n' | tr '\n' ' '), peak GPU0 ${PEAK0} MiB, GPU1 ${PEAK1} MiB"
  grep -h -m1 -E "Error|error" runs/s81-smoke-*.log | head -n 2 | cut -c1-160 | while read -r line; do log "  smoke error: $line"; done
  rm -rf runs/s81-smoke-0 runs/s81-smoke-1 runs/s81-smoke-2 runs/s81-smoke-3; }
SPEED=""
smoke ""
if [ "$SMOKE_OK" != 1 ]; then SPEED="--no-compile"; smoke "$SPEED"; fi
[ "$SMOKE_OK" = 1 ] || { log "STOP: smoke failed with and without compile (runs/s81-smoke-*.log)"; fin; exit 1; }
seq0=$OOM0; seq1=$OOM1; [ "$PEAK0" -le 23800 ] || seq0=1; [ "$PEAK1" -le 23800 ] || seq1=1
run() { local i=$1
  CUDA_VISIBLE_DEVICES=${GPUS[$i]} $TRN $ALL $KD12 $VN $HD $HO $ARCH $COMMON ${ARMS[$i]} $SPEED --seed "${SEEDS[$i]}" --out "runs/${R[$i]}" \
    > "runs/${R[$i]}.log" 2>&1; }
gpu_lane() { local a=$1 b=$2 sequential=$3
  if [ "$sequential" = 1 ]; then run $a; run $b; else run $a & sleep 60; run $b & wait; fi; }
log "training ${R[*]} (seeds ${SEEDS[*]}) '$SPEED' -> GPU0 $( [ $seq0 = 1 ] && echo sequential || echo parallel ), GPU1 $( [ $seq1 = 1 ] && echo sequential || echo parallel )"
gpu_lane 0 1 $seq0 & sleep 60; gpu_lane 2 3 $seq1 & wait
OK=""; for w in "${R[@]}"; do
  if [ -f runs/$w/val_scores_snap.npy ] && [ -f runs/$w/test_scores_snap.npy ]; then OK="$OK $w"
    log "$w: $($PY -I -c "import json; j = json.load(open('runs/$w/run.json')); a = j.get('architecture', {}); print('snap_val', round(j.get('snap_val', 0), 5), 'ssl_causal', a.get('ssl_causal', j.get('ssl_causal')), 'hist_mask', a.get('hist_mask', j.get('hist_mask')), 'seed', j.get('seed'), 'min', round(j.get('minutes', 0)))" 2>/dev/null)"
  else log "WARN: $w did not finish ($(grep -m1 -i 'out of memory\|error' runs/$w.log | cut -c1-120) $(tail -1 runs/$w.log | cut -c1-100))"; fi; done
[ -n "$OK" ] || { log "no run finished"; fin; exit 1; }
PR="$PY -I $P/cs_run.py patched"
s_plain() { CUDA_VISIBLE_DEVICES=$1 $PR scripts/rescore_nn.py --run runs/$2 --snap-states 6 --skip-test --heldout-randp runs/randp $SPL --out runs/$2-ho > runs/$2-ho.log 2>&1; }
s_mask() { CUDA_VISIBLE_DEVICES=$1 $PR $T/score_rulermask.py -- --run runs/$2 --snap-states 6 --skip-test --heldout-randp runs/randp $SPL --out runs/$2-hom > runs/$2-hom.log 2>&1; }
s_lag() { [ -f runs/lagval/HYBRID_OK ] || return 0; CUDA_VISIBLE_DEVICES=$1 $PR scripts/rescore_nn.py --run runs/$2 --skip-test --i2v-dir runs/lagval/tables --out runs/$2-vlag > runs/$2-vlag.log 2>&1; }
s_lmr() { [ -f runs/lm_mask_ruler/OK ] || return 0; CUDA_VISIBLE_DEVICES=$1 $PR $LM/score_rulermask_lm.py --flags runs/lm_mask_ruler -- --run runs/$2 --skip-test --heldout-randp runs/randp $SPL --out runs/$2-holmr > runs/$2-holmr.log 2>&1; }
two() { local fn=$1; shift; while [ $# -gt 0 ]; do $fn 0 $1 & [ $# -gt 1 ] && $fn 1 $2 & wait; shift; [ $# -gt 0 ] && shift; done; }
two s_plain $OK; ho=""; for w in $OK; do [ -f runs/$w-ho/run.json ] && ho="$ho $w"; done
[ -n "$ho" ] && { nice -n 19 env OMP_NUM_THREADS=2 $PY -I $EXP $ho > runs/s81_export.log 2>&1 && { log "plain export ($ho )"; for w in $ho; do rm -rf runs/$w-ho; done; } || log "plain export FAILED"; }
two s_mask $OK; hom=""; for w in $OK; do [ -f runs/$w-hom/run.json ] && hom="$hom $w"; done
[ -n "$hom" ] && { nice -n 19 env OMP_NUM_THREADS=2 $PY -I $T/export_ruler_cache_masked.py $hom > runs/s81_export_masked.log 2>&1 && { log "masked export ($hom )"; for w in $hom; do rm -rf runs/$w-hom; done; } || log "masked export FAILED"; }
for w in $OK; do rm -f runs/$w/snap_states.pt; done
two s_lag $OK
two s_lmr $OK; lmr=""; for w in $OK; do [ -f runs/$w-holmr/run.json ] && lmr="$lmr $w"; done
[ -n "$lmr" ] && { LM_FLAGS=/workspace/avito/runs/lm_mask_ruler LM_OUT=/workspace/agents/main/ruler_cache_lmr LM_SUFFIX=-holmr nice -n 19 env OMP_NUM_THREADS=2 \
    $PY -I $LM/export_ruler_cache_lm.py $lmr > runs/s81_export_lmr.log 2>&1 && { log "LMr export ($lmr )"; for w in $lmr; do rm -rf runs/$w-holmr; done; } || log "LMr export FAILED"; }
log "free $(freem) MB; ready for pull ($OK )"
t0=$(date +%s)
until [ -f runs/S81_PULLED ]; do [ $(( $(date +%s) - t0 )) -ge 3600 ] && { log "no S81_PULLED within 60 min"; break; }; sleep 30; done
fin
