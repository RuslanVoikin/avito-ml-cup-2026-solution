#!/bin/bash
# s32 "unified stack" family (2026-11-17 ~15:50 MSK; adapted from the gpunext_1117 draft
# runs/agents/gpunext_1117/s24_s32_draft.sh md5 f615570d). Four FULL-DATA students of the s31 design (xfeat_f5n 19 columns, f5 head 64
# static outside KD, teacher16, nn-254 recipe, 12 epochs) + `--interleave --key-mix` (unified stack, never run on GPU before), each the
# SEED TWIN of an s31 student (same seed -> identical init / RNG stream; key_mix is the only extra tensor, zero-init; gpunext CPU check):
#   nn-341 = nn-331 + stack (2401), nn-342 = nn-332 + stack (2402), nn-343 = nn-333 + stack (2403), nn-344 = nn-334 + stack (2404).
# Purpose: diversity members for the blend (another architecture on the same information); read-outs: val r25 over the 4 seed pairs.
# Memory: two s31 students use 23.3 of 24.5 GB per GPU; the stack's activation cost is unknown -> CUDA smoke runs TWO stack arms
# together on GPU 0 while sampling nvidia-smi; MODE=pair (two per GPU, ~8 h) iff both smokes pass and the peak <= 23,800 MiB, else
# MODE=waves (one per GPU, two waves, ~9.5 h).
# Pre-registered reading (before any result): stack SUPPORTED iff pooled log-rank t >= 2 and NDCG >= 0 over the 4 pairs (r25), REJECTED
# iff t <= -2; the blend use is decided on public pairs (<= 2) by the probes_1117 discipline, whatever the val verdict.
# Prefix s24_ keeps the finalizer alive. Markers "S32 ..."; ends with "S32 DONE" (also on every STOP).
#   setsid -f nohup bash jobs/s24_s32.sh > runs/s24_s32.out 2>&1 < /dev/null
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "S32 $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
fin() { echo "S32 DONE" >> runs/s19_markers.log; }
R=(nn-341 nn-342 nn-343 nn-344); C=(nn-331 nn-332 nn-333 nn-334); SEEDS=(2401 2402 2403 2404); GPUS=(0 1 0 1)
log "armed (pid $$); waiting for S31 DONE"
until grep -q "^S31 DONE" runs/s19_markers.log; do sleep 60; done
until ! pgrep -f "[s]cripts/(train|rescore)_nn.py" > /dev/null; do sleep 60; done
for r in "${C[@]}"; do
  [ -f runs/$r/val_scores_snap.npy ] && [ -f runs/$r/test_scores_snap.npy ] || { log "STOP: twin $r has no snapshot scores (s31 incomplete)"; fin; exit 1; }
done
for r in "${R[@]}"; do [ -e runs/$r ] && { log "STOP: runs/$r already exists"; fin; exit 1; }; done
[ "$(ls runs/teacher16/train_*_scores.npy 2>/dev/null | wc -l)" = 8 ] || { log "STOP: runs/teacher16 incomplete"; fin; exit 1; }
[ "$(ls /workspace/avito/xfeat_f5n/*_x.npy 2>/dev/null | wc -l)" = 10 ] || { log "STOP: xfeat_f5n incomplete"; fin; exit 1; }
[ -d runs/multi_clean_tables ] || { log "STOP: no runs/multi_clean_tables"; fin; exit 1; }
free=$(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9)
[ "${free:-0}" -ge 2 ] || { log "STOP: only ${free} GB free (4 runs need ~1.4 GB + smoke)"; fin; exit 1; }
TRAIN=$(ls -d data/compact/train_*_* | tr '\n' ' '); ALL=$(for d in $TRAIN; do printf -- "--train %s " "$d"; done)
K16="--amp fp16 --ema 0.999 --distill runs/teacher16 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 12 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states"
COMMON="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --hist-mask 0.15 --mask-aux 1.0"
VN="--i2v-dir runs/multi_clean_tables --i2v-cos 64:192 --xfeat-dir /workspace/avito/xfeat_f5n --xfeat-host --stop-aux 0.3"
HD="--f5-head 64 --f5-head-in static"; ST="--interleave --key-mix"
run() { gpu=$1; out=$2; seed=$3
  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -I scripts/train_nn.py $ALL $K16 $VN $HD $ST --cross-layers 4 --hist-layers 3 --d 192 $COMMON --seed "$seed" --out "runs/$out" > "runs/$out.log" 2>&1; }
# ---- CUDA smoke: two stack arms together on GPU 0 (3 min each, one chunk), peak memory sampled
KS="${K16/--eval-every 8000/--eval-every 300}"; rm -rf runs/smoke-s32a runs/smoke-s32b
smoke() { out=$1
  CUDA_VISIBLE_DEVICES=0 timeout 1800 .venv/bin/python -I scripts/train_nn.py --train data/compact/train_000_063 $KS $VN $HD $ST --max-minutes 3 --cross-layers 4 --hist-layers 3 --d 192 $COMMON --seed 1 --out "runs/$out" > "runs/$out.log" 2>&1; }
( peak=0; while :; do m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 2>/dev/null | tr -dc 0-9); [ -n "$m" ] && [ "$m" -gt "$peak" ] && peak=$m; echo "$peak" > runs/smoke-s32.peak; sleep 5; done ) & mon=$!
smoke smoke-s32a & pa=$!
sleep 20; smoke smoke-s32b & pb=$!
wait $pa; ra=$?; wait $pb; rb=$?
kill "$mon" 2>/dev/null; peak=$(cat runs/smoke-s32.peak 2>/dev/null || echo 99999)
ok=$(python3 -I -c "
import json
try:
    for p in ('runs/smoke-s32a/run.json', 'runs/smoke-s32b/run.json'):
        j = json.load(open(p)); c = j.get('f5_cols') or [0, 0]
        assert j.get('f5_head') == 64 and c[1] - c[0] == 19 and j.get('f5_head_in') == 'static'
        assert 'xfeat_f5n' in (j.get('xfeat_dir') or '') and j.get('distill') == 'runs/teacher16' and not j.get('holdout_randp')
        assert j.get('interleave') and j.get('key_mix')
    print(1)
except Exception as e:
    print(0)")
if [ "$ra" = 0 ] && [ "$rb" = 0 ] && [ "$ok" = 1 ] && [ "${peak:-99999}" -le 23800 ]; then MODE=pair
else
  # one arm alone must work, else stop
  rm -rf runs/smoke-s32a; smoke smoke-s32a; r1=$?
  [ "$r1" = 0 ] && python3 -I -c "import json; j = json.load(open('runs/smoke-s32a/run.json')); assert j.get('interleave') and j.get('key_mix') and j.get('f5_head') == 64" \
    || { log "STOP: CUDA smoke failed alone too (runs/smoke-s32a.log; pair exit $ra / $rb, ok $ok, peak $peak MiB)"; fin; exit 1; }
  MODE=waves
fi
log "smoke OK: pair exit $ra / $rb, arms ok $ok, GPU-0 peak with two arms $peak MiB -> MODE=$MODE"
rm -rf runs/smoke-s32a runs/smoke-s32b runs/smoke-s32.peak
if [ "$MODE" = pair ]; then
  for i in 0 1 2 3; do [ $i -gt 0 ] && sleep 60; run ${GPUS[$i]} ${R[$i]} ${SEEDS[$i]} & done
  ( sleep 1500; for r in "${R[@]}"; do
      if grep -qi "out of memory" runs/$r.log; then log "WARN: $r died with CUDA OOM (runs/$r.log)"
      elif grep -q "chunk_steps" runs/$r.log; then log "$r healthy ($(grep -c chunk_steps runs/$r.log) chunks)"
      else log "WARN: $r has not finished a chunk after 25 min"; fi; done ) &
  wait
  # an OOM victim is re-run alone on its GPU after the wave
  for i in 0 1 2 3; do
    r=${R[$i]}; [ -f runs/$r/run.json ] && grep -q snap_val runs/$r/run.json && continue
    log "re-running $r alone (no complete run.json after the pair wave)"; rm -rf runs/$r; run ${GPUS[$i]} $r ${SEEDS[$i]} &
  done
  wait
else
  run 0 ${R[0]} ${SEEDS[0]} & sleep 60; run 1 ${R[1]} ${SEEDS[1]} & wait
  log "wave 1 done"
  run 0 ${R[2]} ${SEEDS[2]} & sleep 60; run 1 ${R[3]} ${SEEDS[3]} & wait
fi
for r in "${R[@]}"; do
  log "$r: $(python3 -I -c "import json; j = json.load(open('runs/$r/run.json')); print('snap_val', round(j.get('snap_val', 0), 5), 'interleave', j.get('interleave'), 'key_mix', j.get('key_mix'), 'cols', j.get('f5_cols'), 'seed', j.get('seed'))" 2>/dev/null || echo missing) test_snap $([ -f runs/$r/test_scores_snap.npy ] && echo yes || echo NO)"
done
PAIRS=""; for i in 0 1 2 3; do [ -f runs/${R[$i]}/val_scores_snap.npy ] && PAIRS="$PAIRS --pair runs/${C[$i]}/val_scores_snap.npy,runs/${R[$i]}/val_scores_snap.npy"; done
if [ -n "$PAIRS" ]; then
  nice -n 19 .venv/bin/python -I runs/proposals/r25_pair_readout.py data/compact/val --name s32-unified-stack $PAIRS > runs/s32_val_stack.txt 2>&1
  log "s32_val_stack: $(grep -o 'verdict[^:]*: .*' runs/s32_val_stack.txt | tail -1)"
fi
log "free $(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9) GB"
fin
