#!/bin/bash
# s42 ARMED 2026-11-20 12:35 MSK, MODE=S31 via runs/GO_S42; draft md5 77310563.
# B patch pushed to the box (/workspace/agents/gpu_ideas_1120/{nn_stopreg.py,train_nn_stopreg.py}, md5 a1384117 / 0f57fe08).
# What it trains: four students of ONE family chosen by the main line after the 11-21 share probes (170-174). The "label-signal
# bundle" = two default-off training options of the B patch (runs/agents/gpu_ideas_1120/B_training, CPU smoke ALL PASS):
#   --stop-aux-regime shift   the stop-item aux picks the item THIRD from the end in feeds whose last shown position is <= 29 (there the
#                             last item is below average: train16 u_cos percentile 0.458 vs 0.495; the third-from-end non-contact 0.518,
#                             contact 41 %), none at position 30, the last item at >= 31 (0.547 vs 0.475 for its neighbours) - today
#                             18 % of the aux's feeds push a below-average item to rank 1;
#   --randp-weight 2 --randp-weight-on label   label CE of the randomized (test-like, P > 0.5) train feeds x2 (normalised per batch),
#                             KD unchanged - the two measured "label signal on randomized feeds" effects: full data (+66K randomized
#                             feeds) +0.0009 +- 0.0005 per family on val; label-informed (leaky) KD targets on them +0.0005 +- 0.0002 (s39).
# The GO file runs/GO_S42 holds the MODE (first word); runs/NO_S42 -> exit. No file by GO_END -> exit without training.
#   MODE=S31   production: full-data S31 recipe (s24_s31.sh: f5n + head 64 static, KD teacher16) + bundle, seeds 2401-2404 = twins of
#              nn-331..334 -> nn-471..474. Val read only (r25 log-rank, 4 pairs). Trigger: the S31-heavy 11-21 probes (170 / 172 / 174)
#              beat 124 on average (at S31 share >= 0.6, four seeds make the slot seed-starved).
#   MODE=F5R   F5R recipe (311 / 313: f5r, KD teacherT15, hold-out): nn-475 / 476 = bundle twins of nn-311 / 313 (seeds 2101 / 2102),
#              nn-477 / 478 = plain F5R, new seeds 2921 / 2922 (F5R slot k 2 -> 4..6). Held-out rescoring + (masked) ruler export.
#              Trigger: the F5R-heavy probes (171 / 174) beat 124 on average.
#   MODE=F5RH  as F5R, but nn-477 / 478 = "F5R + next head" twins of nn-311 / 313 (seeds 2101 / 2102): xfeat_f5n with its 4
#              next-appearance columns (15:19) moved into a label-only f5 head (--f5-head 64 --f5-head-cols 15:19 --f5-head-in static),
#              main path = the 15 f5r columns, KD teacherT15 - at init an exact twin of nn-311 / 313 (main-path inputs identical, the head is
#              zero-init on a forked RNG). Tests "next-appearance info through a label head (S31-style) beats it through the T15n teacher".
#   MODE=INFO  information only: hold-out S31 twins of nn-411..414 (seeds 3101-3104) + bundle -> nn-481..484, 4 ruler pairs (se ~0.0001).
#              Only if the bundle must be decided before a later production night; NOT recommended on its own (E ~ +0.00005).
# Cost ~ 8.5 h training (two per GPU) + ~0.5-1 h rescoring / export (F5R*, INFO) ~ $11-12.
#   copy as jobs/s24_s42.sh on the box;  setsid -f nohup bash jobs/s24_s42.sh > runs/s24_s42.out 2>&1 < /dev/null
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "S42 $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
fin() { echo "S42 DONE" >> runs/s19_markers.log; }
P=/workspace/agents/gpu_ideas_1120
NN_ORIG=3dca47ad; TR_ORIG=85b890df          # box code before the patch (= local src/avito/nn.py, scripts/train_nn.py on 11-20)
NN_NEW=a1384117; TR_NEW=0f57fe08            # md5 (8 chars) of the staged patched copies
GO_END=$(date -d "2026-11-22 06:00 UTC" +%s)
log "armed (pid $$): bundle night (stop-aux regime shift + randomized-feed label weight x2); waits for runs/GO_S42 (MODE) or NO_S42"
until [ -f runs/GO_S42 ] || [ -f runs/NO_S42 ]; do
  [ "$(date +%s)" -ge "$GO_END" ] && { log "STOP: no GO_S42 / NO_S42 by GO_END"; fin; exit 0; }
  sleep 60
done
[ -f runs/NO_S42 ] && { log "STOP: NO_S42 ($(head -c 200 runs/NO_S42))"; fin; exit 0; }
MODE=$(awk '{print $1; exit}' runs/GO_S42)
S31HD="--f5-head 64 --f5-head-in static"; HYB="--f5-head 64 --f5-head-cols 15:19 --f5-head-in static"
HOF="--holdout-randp runs/randp --holdout-thr 0.5"
case "$MODE" in   # per student: run name, seed, twin, bundle on/off, xfeat dir, head flags; one teacher and hold-out choice per mode
  S31)  R=(nn-471 nn-473 nn-472 nn-474); SEEDS=(2401 2403 2402 2404); TW=(nn-331 nn-333 nn-332 nn-334); ARMED=(1 1 1 1)
        XFS=(xfeat_f5n xfeat_f5n xfeat_f5n xfeat_f5n); HDS=("$S31HD" "$S31HD" "$S31HD" "$S31HD"); TEACH=teacher16; HO=""; RULER=0 ;;
  F5R)  R=(nn-475 nn-477 nn-476 nn-478); SEEDS=(2101 2921 2102 2922); TW=(nn-311 - nn-313 -); ARMED=(1 0 1 0)
        XFS=(xfeat_f5r xfeat_f5r xfeat_f5r xfeat_f5r); HDS=("" "" "" ""); TEACH=teacherT15; HO="$HOF"; RULER=1 ;;
  F5RH) R=(nn-475 nn-477 nn-476 nn-478); SEEDS=(2101 2101 2102 2102); TW=(nn-311 nn-311 nn-313 nn-313); ARMED=(1 0 1 0)
        XFS=(xfeat_f5r xfeat_f5n xfeat_f5r xfeat_f5n); HDS=("" "$HYB" "" "$HYB"); TEACH=teacherT15; HO="$HOF"; RULER=1 ;;
  INFO) R=(nn-481 nn-483 nn-482 nn-484); SEEDS=(3101 3103 3102 3104); TW=(nn-411 nn-413 nn-412 nn-414); ARMED=(1 1 1 1)
        XFS=(xfeat_f5n xfeat_f5n xfeat_f5n xfeat_f5n); HDS=("$S31HD" "$S31HD" "$S31HD" "$S31HD"); TEACH=teacher16; HO="$HOF"; RULER=1 ;;
  *) log "STOP: unknown MODE '$MODE' in runs/GO_S42"; fin; exit 1 ;;
esac
GPUS=(0 0 1 1)
log "GO_S42 MODE=$MODE: ${R[*]} seeds ${SEEDS[*]} twins ${TW[*]} bundle ${ARMED[*]} xfeat ${XFS[*]}"
until ! pgrep -f "[s]cripts/(train|rescore)_nn.py|score_(vmask|rulermask).py" > /dev/null; do sleep 60; done
for r in "${R[@]}"; do [ -e runs/$r ] && { log "STOP: runs/$r already exists"; fin; exit 1; }; done
[ "$(ls runs/$TEACH/train_*_scores.npy 2>/dev/null | wc -l)" = 8 ] || { log "STOP: runs/$TEACH incomplete"; fin; exit 1; }
for x in $(printf '%s\n' "${XFS[@]}" | sort -u); do
  [ "$(ls /workspace/avito/$x/*_x.npy 2>/dev/null | wc -l)" = 10 ] || { log "STOP: $x incomplete"; fin; exit 1; }; done
[ "$(ls runs/randp/train_*_randp.npy 2>/dev/null | wc -l)" = 8 ] || { log "STOP: runs/randp incomplete (needed by --randp-weight)"; fin; exit 1; }
[ -d runs/multi_clean_tables ] || { log "STOP: tables missing"; fin; exit 1; }
free=$(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9); [ "${free:-0}" -ge 3 ] || { log "STOP: only ${free} GB free"; fin; exit 1; }
# ---- deploy the patch (md5-checked; originals kept; default path bit-identical, CPU-checked)
m_nn=$(md5sum src/avito/nn.py | cut -c1-8); m_tr=$(md5sum scripts/train_nn.py | cut -c1-8)
if [ "$m_nn" = "$NN_NEW" ] && [ "$m_tr" = "$TR_NEW" ]; then log "patch already deployed"
elif [ "$m_nn" = "$NN_ORIG" ] && [ "$m_tr" = "$TR_ORIG" ]; then
  [ "$(md5sum < $P/nn_stopreg.py | cut -c1-8)" = "$NN_NEW" ] && [ "$(md5sum < $P/train_nn_stopreg.py | cut -c1-8)" = "$TR_NEW" ] \
    || { log "STOP: staged patch md5 wrong"; fin; exit 1; }
  [ -f $P/orig_nn_$NN_ORIG.py ] || cp src/avito/nn.py $P/orig_nn_$NN_ORIG.py
  [ -f $P/orig_train_nn_$TR_ORIG.py ] || cp scripts/train_nn.py $P/orig_train_nn_$TR_ORIG.py
  [ "$(md5sum < $P/orig_nn_$NN_ORIG.py | cut -c1-8)" = "$NN_ORIG" ] && [ "$(md5sum < $P/orig_train_nn_$TR_ORIG.py | cut -c1-8)" = "$TR_ORIG" ] \
    || { log "STOP: backup of the original code has a wrong md5"; fin; exit 1; }
  cp $P/nn_stopreg.py src/avito/nn.py && cp $P/train_nn_stopreg.py scripts/train_nn.py
  log "patch deployed: nn $(md5sum < src/avito/nn.py | cut -c1-8), train_nn $(md5sum < scripts/train_nn.py | cut -c1-8)"
else log "STOP: unexpected code md5 nn $m_nn train_nn $m_tr"; fin; exit 1; fi
restore() { cp $P/orig_nn_$NN_ORIG.py src/avito/nn.py && cp $P/orig_train_nn_$TR_ORIG.py scripts/train_nn.py \
  && log "original code restored (nn $(md5sum < src/avito/nn.py | cut -c1-8), train_nn $(md5sum < scripts/train_nn.py | cut -c1-8))"; }
TRAIN=$(ls -d data/compact/train_*_* | tr '\n' ' '); ALL=$(for d in $TRAIN; do printf -- "--train %s " "$d"; done)
SPL=$(for d in $TRAIN; do printf -- "--score-split %s " "$d"; done)
KD="--amp fp16 --ema 0.999 --distill runs/$TEACH --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 12 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states"
COMMON="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --hist-mask 0.15 --mask-aux 1.0"
BUNDLE="--stop-aux-regime shift --randp-weight 2 --randp-weight-on label --randp-weight-dir runs/randp --randp-weight-thr 0.5"
flags() { i=$1; arm=""; [ "${ARMED[$i]}" = 1 ] && arm="$BUNDLE"   # every student-specific option of student i
  echo "--i2v-dir runs/multi_clean_tables --i2v-cos 64:192 --xfeat-dir /workspace/avito/${XFS[$i]} --xfeat-host --stop-aux 0.3 ${HDS[$i]} $HO $arm"; }
run() { i=$1
  CUDA_VISIBLE_DEVICES=${GPUS[$i]} .venv/bin/python -I scripts/train_nn.py $ALL $KD $(flags $i) --cross-layers 4 --hist-layers 3 --d 192 $COMMON --seed "${SEEDS[$i]}" --out "runs/${R[$i]}" > "runs/${R[$i]}.log" 2>&1; }
# ---- CUDA smoke: the configurations of students 0 and 1 (= the GPU-0 pair) together on GPU 0, 3 min each, peak memory sampled
KS="${KD/--eval-every 8000/--eval-every 300}"; rm -rf runs/smoke-s42a runs/smoke-s42b
( nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 -l 5 > runs/smoke-s42.mem ) & MON=$!
for i in 0 1; do x=$([ $i = 0 ] && echo a || echo b)
  CUDA_VISIBLE_DEVICES=0 timeout 1800 .venv/bin/python -I scripts/train_nn.py --train data/compact/train_000_063 $KS $(flags $i) \
    --max-minutes 3 --cross-layers 4 --hist-layers 3 --d 192 $COMMON --seed 1 --out runs/smoke-s42$x > runs/smoke-s42$x.log 2>&1 & done
for p in $(jobs -p); do [ "$p" = "$MON" ] || wait "$p"; done; kill $MON 2>/dev/null
peak=$(sort -n runs/smoke-s42.mem | tail -1)
for i in 0 1; do x=$([ $i = 0 ] && echo a || echo b)
  python3 -I -c "
import json, sys
j = json.load(open('runs/smoke-s42$x/run.json')); armed, xf, hd, ho = sys.argv[1] == '1', sys.argv[2], sys.argv[3], sys.argv[4]
assert (j.get('stop_aux_regime') == 'shift' and j.get('randp_weight') == 2.0 and j.get('randp_weight_on') == 'label') == armed, 'bundle'
assert armed or ('stop_aux_regime' not in j and 'randp_weight' not in j), 'unarmed student carries options'
assert j.get('distill') == 'runs/$TEACH' and xf in (j.get('xfeat_dir') or ''), (j.get('distill'), j.get('xfeat_dir'))
assert bool(j.get('holdout_randp')) == bool(ho), ('hold-out', j.get('holdout_randp'))
assert (j.get('f5_head') == 64) == bool(hd), ('head', j.get('f5_head'))
if 'f5-head-cols' in hd:
    assert j.get('n_numeric') == 31 and j.get('f5_cols') == [26, 30], ('hybrid columns', j.get('n_numeric'), j.get('f5_cols'))
print('params', j.get('parameters'), 'n_numeric', j.get('n_numeric'), 'f5_cols', j.get('f5_cols'))" "${ARMED[$i]}" "${XFS[$i]}" "${HDS[$i]}" "$HO" >> runs/smoke-s42$x.log 2>&1 \
    || { log "STOP: smoke $x failed / wrong arm (runs/smoke-s42$x.log)"; restore; fin; exit 1; }
done
log "smoke OK (peak GPU-0 memory of the pair ${peak} MiB; a: $(tail -1 runs/smoke-s42a.log); b: $(tail -1 runs/smoke-s42b.log))"
rm -rf runs/smoke-s42a runs/smoke-s42b runs/smoke-s42.mem
if [ "${peak:-99999}" -le 23800 ]; then
  for i in 0 1 2 3; do [ $i -gt 0 ] && sleep 60; run $i & done; wait
else
  log "peak ${peak} MiB > 23800 -> waves (one per GPU)"
  run 0 & sleep 60; run 2 & wait
  run 1 & sleep 60; run 3 & wait
fi
for i in 0 1 2 3; do r=${R[$i]}
  if [ ! -f runs/$r/test_scores_snap.npy ]; then log "$r has no test snapshot -> re-run alone on GPU ${GPUS[$i]}"; mv runs/$r runs/$r-fail1 2>/dev/null; mv runs/$r.log runs/$r-fail1.log 2>/dev/null
    run $i; fi
  log "$r: $(python3 -I -c "import json; j = json.load(open('runs/$r/run.json')); print('snap_val', round(j.get('snap_val', 0), 5), 'seed', j.get('seed'), 'stop_aux_regime', j.get('stop_aux_regime'), 'randp_weight', j.get('randp_weight'), 'f5_cols', j.get('f5_cols'), 'holdout', j.get('holdout_feeds'))" 2>/dev/null || echo missing) (twin ${TW[$i]})"
done
restore   # the options are training-only: rescoring with the original code is exact (CPU smoke 2c)
if [ "$RULER" = 1 ]; then
  score() { gpu=$1; r=$2; [ -e runs/$r-ho ] || CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -I scripts/rescore_nn.py --run runs/$r --snap-states 6 --skip-test --heldout-randp runs/randp $SPL --out runs/$r-ho > runs/$r-ho.log 2>&1; }
  score 0 ${R[0]} & score 1 ${R[2]} & wait
  score 0 ${R[1]} & score 1 ${R[3]} & wait
  for r in "${R[@]}"; do [ -d runs/$r-ho ] || log "WARN: no runs/$r-ho"; done
  nice -n 19 env OMP_NUM_THREADS=2 .venv/bin/python -I /workspace/agents/main/export_ruler_cache.py ${R[*]} > runs/s42_export.log 2>&1 \
    && log "ruler export done (${R[*]})" || log "ruler export FAILED ($(tail -2 runs/s42_export.log | tr '\n' ' ' | cut -c1-160))"
  T=/workspace/agents/research_1119/maskruler   # masked ruler (s41 pattern), optional
  if [ -f $T/score_rulermask.py ] && [ -f $T/export_ruler_cache_masked.py ]; then
    mscore() { gpu=$1; r=$2; [ -e runs/$r-hom ] || CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -I $T/score_rulermask.py -- --run runs/$r --snap-states 6 --skip-test --heldout-randp runs/randp $SPL --out runs/$r-hom > runs/$r-hom.log 2>&1; }
    mscore 0 ${R[0]} & mscore 1 ${R[2]} & wait
    mscore 0 ${R[1]} & mscore 1 ${R[3]} & wait
    nice -n 19 env OMP_NUM_THREADS=2 .venv/bin/python -I $T/export_ruler_cache_masked.py ${R[*]} > runs/s42_export_masked.log 2>&1 \
      && log "masked ruler export done" || log "masked ruler export FAILED"
  fi
fi
log "ready for pull (${R[*]}, MODE=$MODE)"
t0=$(date +%s)
until [ -f runs/S42_PULLED ]; do [ $(( $(date +%s) - t0 )) -ge 5400 ] && { log "no S42_PULLED within 90 min -> release the box"; break; }; sleep 30; done
log "free $(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9) GB"
fin
