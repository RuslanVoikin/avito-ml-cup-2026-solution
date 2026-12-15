#!/bin/bash
# s84 (28.11 ~11:45 MSK; research note on the TEACHER FORM; box: jobs/s24_s84.sh), after H7.
# Why: our teacher = mean of within-feed z-scores; as a soft target it is no better than one model (val cross-entropy to contacts: F5N
#   single 3.7235, raw mean 3.7147, z-mean 3.7220; S31 3.7198 / 3.7150 / 3.7245): dividing by the feed spread erases how confident the
#   models are. A teammate measured the same. Ranking is equal; the effect on students is unknown (P ≈ 0.2-0.25 of +0.0005 per student).
# Steps: 1. re-score train (+ val) with two of teacher16's members, nn-184 and nn-192 (multi_clean tables, as s20) -> runs/nn-1xx-trc2;
#   the third member nn-194 needs runs/aud_small_tables, lost in the 26.11 migration, so teacher16 itself cannot be rebuilt;
#   2. jobs/box/tform/make_teacher_forms.py: check the re-score reproduces the members' val scores (corr >= 0.9999), then write BOTH forms
#   from the same two members: runs/teacher16z2 (z-mean, ours) and runs/teacher16raw2 (mean of centred raw scores, the teammate's form);
#   3. bench students of the 411..414 recipe (incl. end-bias / stop-aux, ruler hold-out) that differ ONLY in the teacher form, same seeds:
#   z2 = nn-1531 (3101) / nn-1532 (3102) on GPU 0, raw2 = nn-1533 (3101) / nn-1534 (3102) on GPU 1; 4. rulers, exports, pull point.
# Read (pre-registered 28.11): raw2 − z2, 2 same-seed pairs pooled: ADOPT-CANDIDATE if PLAIN ruler >= +0.0005 with log-rank t >= 2.5,
#   masked >= 0, val >= −0.0004; REJECTED if plain <= 0; otherwise no evidence. Side read: z2 vs the 411 / 412 twins (= what nn-194 adds to
#   the teacher). Cost ≈ 0.7 h re-score + 5.7 h + 0.4 h ≈ $8.5.
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "S84 $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
fin() { echo "S84 DONE" >> runs/s19_markers.log; }
freem() { df -BM --output=avail /workspace | tail -1 | tr -dc 0-9; }
PY=.venv/bin/python; P=/workspace/agents/main/cs; T=/workspace/agents/research_1119/maskruler; EXP=/workspace/agents/main/export_ruler_cache.py
LM=/workspace/agents/main/lm
R=(nn-1531 nn-1532 nn-1533 nn-1534); SEEDS=(3101 3102 3101 3102); GPUS=(0 0 1 1)
TW="--hist-mask 0.15 --end-bias --stop-aux 0.3 --distill-form softmax --distill-weight 2.0"
ARMS=("$TW --distill runs/teacher16z2" "$TW --distill runs/teacher16z2" "$TW --distill runs/teacher16raw2" "$TW --distill runs/teacher16raw2")
log "armed (pid $$): teacher form: re-score nn-184 / nn-192 -> teacher16z2 + teacher16raw2 -> students z2 nn-1531/1532, raw2 nn-1533/1534, after ${S84_AFTER:-nothing}"
MARK0=$(wc -l < runs/s19_markers.log)  # S84_AFTER=<job tag>: its pull point / DONE written AFTER this launch (stale markers ignored)
if [ -n "${S84_AFTER:-}" ]; then
  END=$(( $(date +%s) + 12 * 3600 ))
  until tail -n +$((MARK0 + 1)) runs/s19_markers.log | grep -Eq "^${S84_AFTER} [0-9]{2}:[0-9]{2} (export: |free ).*ready for pull|^${S84_AFTER} DONE"; do
    [ "$(date +%s)" -ge "$END" ] && { log "STOP: ${S84_AFTER} never finished"; fin; exit 1; }; sleep 60; done
  log "after ${S84_AFTER}"
fi
until ! pgrep -f "[0]4_train_member.py|[0]5_build_teacher.py|[s]cripts/(train|rescore)_nn.py|[t]rain_nn_[a-z]*.py|[s]core_rulermask|[a-z]*_run.py" > /dev/null; do sleep 30; done
log "GPUs free"
[ "$(md5sum < $P/out/nn_cs.py | cut -c1-8)" = efa9aa6d ] && [ "$(md5sum < $P/out/train_nn_cs.py | cut -c1-8)" = 835b556e ] || { log "STOP: patch md5"; fin; exit 1; }
for r in "${R[@]}" s84-smoke-0 s84-smoke-1 s84-smoke-2 s84-smoke-3; do [ -e runs/$r ] && { log "STOP: runs/$r exists"; fin; exit 1; }; done
[ "$(ls runs/randp/train_*_randp.npy 2>/dev/null | wc -l)" = 8 ] || { log "STOP: runs/randp incomplete"; fin; exit 1; }
[ "$(ls runs/teacher16/train_*_scores.npy 2>/dev/null | wc -l)" = 8 ] || { log "STOP: runs/teacher16 incomplete"; fin; exit 1; }
TRAIN=$(ls -d data/compact/train_*_* | tr '\n' ' '); SCORE=$(for d in $TRAIN; do printf -- "--score-split %s " "$d"; done)
[ -e runs/multi_clean_tables ] || { log "STOP: runs/multi_clean_tables missing"; fin; exit 1; }
for m in nn-184 nn-192; do [ -f runs/$m/model.pt ] || { log "STOP: runs/$m/model.pt missing"; fin; exit 1; }; done
rescore() {  # gpu run tables (s20's teacher16 re-score, new output name; train chunks + val)
  [ "$(ls runs/$2-trc2/train_*_scores.npy 2>/dev/null | wc -l)" = 8 ] && return 0
  CUDA_VISIBLE_DEVICES=$1 $PY -I scripts/rescore_nn.py --run "runs/$2" --skip-test $SCORE --i2v-dir "$3" --out "runs/$2-trc2" > "runs/$2-trc2.log" 2>&1; }
if [ "$(ls runs/teacher16raw2/train_*_scores.npy 2>/dev/null | wc -l)" != 8 ] || [ "$(ls runs/teacher16z2/train_*_scores.npy 2>/dev/null | wc -l)" != 8 ]; then
  log "re-scoring train with nn-184 (GPU 0) and nn-192 (GPU 1)"
  rescore 0 nn-184 runs/multi_clean_tables & rescore 1 nn-192 runs/multi_clean_tables & wait
  for m in nn-184 nn-192; do [ "$(ls runs/$m-trc2/train_*_scores.npy 2>/dev/null | wc -l)" = 8 ] && [ -f runs/$m-trc2/val_scores.npy ] \
    || { log "STOP: re-score of $m failed ($(tail -n 1 runs/$m-trc2.log | cut -c1-120))"; fin; exit 1; }; done
  nice -n 10 $PY -I /workspace/agents/main/tform/make_teacher_forms.py > runs/s84_tform.log 2>&1
  grep -q "^TFORM_OK" runs/s84_tform.log || { log "STOP: $(tail -n 3 runs/s84_tform.log | tr '\n' ' ' | cut -c1-220)"; fin; exit 1; }
fi
log "teachers ready: $(grep -E 'corr|TFORM_OK' runs/s84_tform.log | tr '\n' ' ' | cut -c1-260)"
for m in nn-184 nn-192; do rm -rf runs/$m-trc2; done
free=$(freem); [ "${free:-0}" -ge 3000 ] || { log "STOP: only ${free} MB free"; fin; exit 1; }
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
SPL=$(for d in data/compact/train_*_*; do printf -- "--score-split %s " "$d"; done)
KD16=""   # the teacher is in ARMS (z2 / raw2)
KD12="--amp fp16 --ema 0.999 $KD16 --eval-every 8000 --epochs 12 --fast --snap-evals 6 --snap-evals-long 12 --save-snap-states"   # --end-bias is in ARMS
COMMON="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --mask-aux 1.0"   # --hist-mask is in ARMS
VN="--i2v-dir runs/multi_clean_tables --i2v-cos 64:192 --xfeat-dir /workspace/avito/xfeat_f5n --xfeat-host"   # --stop-aux is in ARMS
HD="--f5-head 64 --f5-head-in static"
HO="--holdout-randp runs/randp --holdout-thr 0.5"
ARCH="--cross-layers 4 --hist-layers 3 --d 192"
TRN="$PY -I $P/cs_run.py patched $P/out/train_nn_cs.py"
# ---- GPU smoke: all four arms at once (2 per GPU, as in the bench) for <= 10 min each; peak memory per GPU; the causal loss must reach
# the training loss at step 0 ("ssl_causal_first", printed after the first compiled forward / backward) and no run may crash.
# A run passes when it printed the first causal loss and was still training when the 10-min timeout stopped it (exit 124); an
# out-of-memory crash puts its GPU's two bench runs one after the other instead of failing the bench.
smoke() { local extra=$1 i p0 p1 MON rc; rm -rf runs/s84-smoke-0 runs/s84-smoke-1 runs/s84-smoke-2 runs/s84-smoke-3
  ( nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -l 5 > runs/s84-smoke.mem ) & MON=$!
  for i in 0 1 2 3; do
    ( CUDA_VISIBLE_DEVICES=${GPUS[$i]} timeout 600 $TRN $ALL $KD12 $VN $HD $HO $ARCH $COMMON ${ARMS[$i]} $extra --seed ${SEEDS[$i]} \
        --out runs/s84-smoke-$i > runs/s84-smoke-$i.log 2>&1; echo $? > runs/s84-smoke-$i.rc ) &
    sleep 20
  done
  for p in $(jobs -p); do [ "$p" = "$MON" ] || wait "$p"; done; kill $MON 2>/dev/null
  SMOKE_OK=1; OOM0=0; OOM1=0
  for i in 0 1 2 3; do
    rc=$(cat runs/s84-smoke-$i.rc 2>/dev/null)
    if grep -q -i "out of memory" runs/s84-smoke-$i.log; then [ ${GPUS[$i]} = 0 ] && OOM0=1 || OOM1=1
    elif ! grep -q '"chunk"' runs/s84-smoke-$i.log || [ "$rc" != 124 ]; then SMOKE_OK=0; fi
  done
  p0=$(awk -F', ' '$1 == 0 {print $2}' runs/s84-smoke.mem | sort -n | tail -1); p1=$(awk -F', ' '$1 == 1 {print $2}' runs/s84-smoke.mem | sort -n | tail -1)
  PEAK0=${p0:-99999}; PEAK1=${p1:-99999}
  log "smoke '${extra}': ok ${SMOKE_OK} (exit codes $(cat runs/s84-smoke-?.rc 2>/dev/null | tr '\n' ' '); OOM GPU0 ${OOM0} GPU1 ${OOM1}), chunks loaded $(grep -l '"chunk"' runs/s84-smoke-*.log 2>/dev/null | wc -l), peak GPU0 ${PEAK0} MiB, GPU1 ${PEAK1} MiB"
  grep -h -m1 -E "Error|error" runs/s84-smoke-*.log | head -n 2 | cut -c1-160 | while read -r line; do log "  smoke error: $line"; done
  rm -rf runs/s84-smoke-0 runs/s84-smoke-1 runs/s84-smoke-2 runs/s84-smoke-3; }
SPEED=""
smoke ""
if [ "$SMOKE_OK" != 1 ]; then SPEED="--no-compile"; smoke "$SPEED"; fi
[ "$SMOKE_OK" = 1 ] || { log "STOP: smoke failed with and without compile (runs/s84-smoke-*.log)"; fin; exit 1; }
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
    log "$w: $($PY -I -c "import json; j = json.load(open('runs/$w/run.json')); a = j.get('architecture', {}); print('snap_val', round(j.get('snap_val', 0), 5), 'distill', j.get('distill'), 'stop_aux', j.get('stop_aux', 0), 'hist_mask', a.get('hist_mask', j.get('hist_mask')), 'seed', j.get('seed'), 'min', round(j.get('minutes', 0)))" 2>/dev/null)"
  else log "WARN: $w did not finish ($(grep -m1 -i 'out of memory\|error' runs/$w.log | cut -c1-120) $(tail -1 runs/$w.log | cut -c1-100))"; fi; done
[ -n "$OK" ] || { log "no run finished"; fin; exit 1; }
PR="$PY -I $P/cs_run.py patched"
s_plain() { CUDA_VISIBLE_DEVICES=$1 $PR scripts/rescore_nn.py --run runs/$2 --snap-states 6 --skip-test --heldout-randp runs/randp $SPL --out runs/$2-ho > runs/$2-ho.log 2>&1; }
s_mask() { CUDA_VISIBLE_DEVICES=$1 $PR $T/score_rulermask.py -- --run runs/$2 --snap-states 6 --skip-test --heldout-randp runs/randp $SPL --out runs/$2-hom > runs/$2-hom.log 2>&1; }
s_lag() { [ -f runs/lagval/HYBRID_OK ] || return 0; CUDA_VISIBLE_DEVICES=$1 $PR scripts/rescore_nn.py --run runs/$2 --skip-test --i2v-dir runs/lagval/tables --out runs/$2-vlag > runs/$2-vlag.log 2>&1; }
s_lmr() { [ -f runs/lm_mask_ruler/OK ] || return 0; CUDA_VISIBLE_DEVICES=$1 $PR $LM/score_rulermask_lm.py --flags runs/lm_mask_ruler -- --run runs/$2 --skip-test --heldout-randp runs/randp $SPL --out runs/$2-holmr > runs/$2-holmr.log 2>&1; }
two() { local fn=$1; shift; while [ $# -gt 0 ]; do $fn 0 $1 & [ $# -gt 1 ] && $fn 1 $2 & wait; shift; [ $# -gt 0 ] && shift; done; }
two s_plain $OK; ho=""; for w in $OK; do [ -f runs/$w-ho/run.json ] && ho="$ho $w"; done
[ -n "$ho" ] && { nice -n 19 env OMP_NUM_THREADS=2 $PY -I $EXP $ho > runs/s84_export.log 2>&1 && { log "plain export ($ho )"; for w in $ho; do rm -rf runs/$w-ho; done; } || log "plain export FAILED"; }
two s_mask $OK; hom=""; for w in $OK; do [ -f runs/$w-hom/run.json ] && hom="$hom $w"; done
[ -n "$hom" ] && { nice -n 19 env OMP_NUM_THREADS=2 $PY -I $T/export_ruler_cache_masked.py $hom > runs/s84_export_masked.log 2>&1 && { log "masked export ($hom )"; for w in $hom; do rm -rf runs/$w-hom; done; } || log "masked export FAILED"; }
for w in $OK; do rm -f runs/$w/snap_states.pt; done
two s_lag $OK
two s_lmr $OK; lmr=""; for w in $OK; do [ -f runs/$w-holmr/run.json ] && lmr="$lmr $w"; done
[ -n "$lmr" ] && { LM_FLAGS=/workspace/avito/runs/lm_mask_ruler LM_OUT=/workspace/agents/main/ruler_cache_lmr LM_SUFFIX=-holmr nice -n 19 env OMP_NUM_THREADS=2 \
    $PY -I $LM/export_ruler_cache_lm.py $lmr > runs/s84_export_lmr.log 2>&1 && { log "LMr export ($lmr )"; for w in $lmr; do rm -rf runs/$w-holmr; done; } || log "LMr export FAILED"; }
log "free $(freem) MB; ready for pull ($OK )"
t0=$(date +%s)
until [ -f runs/S84_PULLED ]; do [ $(( $(date +%s) - t0 )) -ge 3600 ] && { log "no S84_PULLED within 60 min"; break; }; sleep 30; done
fin
