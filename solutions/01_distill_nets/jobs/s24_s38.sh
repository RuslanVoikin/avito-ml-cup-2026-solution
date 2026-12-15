#!/bin/bash
# s38 (2026-11-19 ~13:40 MSK) = the s37 recipe (s31: f5n + f5 head + KD teacher16, hold-out)
# x4 WITH --attn-embed 8 (decoupled attention embeddings, DARE / DSI-TIN; archlit_1119), the SAME seeds 3101-3104 => four twin pairs
# nn-421/411, nn-422/412, nn-423/413, nn-424/414 (shared parameters and RNG stream identical at init, CPU-checked by archlit_1119).
# Based on runs/agents/archlit_1119/s38_attnemb_draft.sh (9ac466dd) with the main line's changes:
#   * waits until s37x has finished rescoring nn-411..414 ("S37X .. rescoring done") and no train / rescore process runs;
#   * deploys the patch itself: src/avito/nn.py 3dca47ad -> 5d4e8d05 (archlit_1119 build) and scripts/train_nn.py 85b890df (the BOX
#     version, with --holdout-randp) -> a83a39aa (the same 7-line patch re-applied to the box version); originals backed up;
#     option off = bit-identical model (CPU-checked);
#   * releases the HOLDN job (runs/RELEASE_NEXT) once training starts;
#   * memory fallback: if two copies on one GPU peak above 23.8 GB, trains nn-421 (GPU 0) and nn-422 (GPU 1) only;
#   * rescoring taken from R / GPUS (the s37 lesson), ruler-cache export of its own runs, then holds the box (max 90 min) until the
#     local watcher n90 has pulled snapshots + ruler cache and touched runs/S38_PULLED.
# Markers "S38 ..."; ends with "S38 DONE".   copy as jobs/s24_s38.sh;  setsid -f nohup bash jobs/s24_s38.sh > runs/s24_s38.out 2>&1 < /dev/null
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "S38 $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
fin() { echo "S38 DONE" >> runs/s19_markers.log; }
R=(nn-421 nn-423 nn-422 nn-424); SEEDS=(3101 3103 3102 3104); GPUS=(0 0 1 1)
P=/workspace/agents/main/attnemb
log "armed (pid $$): waits for S37X rescoring done, deploys the attn-embed patch, smoke, trains ${R[*]} (seeds ${SEEDS[*]})"
until grep -q "^S37X .*rescoring done" runs/s19_markers.log; do sleep 60; done
until ! pgrep -f "[s]cripts/(train|rescore)_nn.py" > /dev/null; do sleep 60; done
for r in "${R[@]}"; do [ -e runs/$r ] && { log "STOP: runs/$r exists"; fin; exit 1; }; done
# --- deploy the patch (md5-checked; originals kept)
m_nn=$(md5sum src/avito/nn.py | cut -c1-8); m_tr=$(md5sum scripts/train_nn.py | cut -c1-8)
if [ "$m_nn" = 5d4e8d05 ] && [ "$m_tr" = a83a39aa ]; then log "patch already deployed"
elif [ "$m_nn" = 3dca47ad ] && [ "$m_tr" = 85b890df ]; then
  cp -n src/avito/nn.py $P/orig_nn_3dca47ad.py && cp -n scripts/train_nn.py $P/orig_train_nn_85b890df.py
  [ "$(md5sum < $P/nn.py | cut -c1-8)" = 5d4e8d05 ] && [ "$(md5sum < $P/train_nn.py | cut -c1-8)" = a83a39aa ] || { log "STOP: staged patch md5 wrong"; fin; exit 1; }
  cp $P/nn.py src/avito/nn.py && cp $P/train_nn.py scripts/train_nn.py
  log "patch deployed: nn.py $(md5sum < src/avito/nn.py | cut -c1-8), train_nn.py $(md5sum < scripts/train_nn.py | cut -c1-8) (originals in $P)"
else log "STOP: unexpected code md5 nn.py $m_nn train_nn.py $m_tr"; fin; exit 1; fi
grep -q -- "--attn-embed" scripts/train_nn.py && grep -q "attn_embed" src/avito/nn.py && grep -q -- "--holdout-randp" scripts/train_nn.py || { log "STOP: code check failed"; fin; exit 1; }
grep -q -- "--heldout-randp" scripts/rescore_nn.py || { log "STOP: no hold-out code in rescore_nn.py"; fin; exit 1; }
[ "$(ls runs/randp/train_*_randp.npy 2>/dev/null | wc -l)" = 8 ] || { log "STOP: runs/randp incomplete"; fin; exit 1; }
[ "$(ls runs/teacher16/train_*_scores.npy 2>/dev/null | wc -l)" = 8 ] || { log "STOP: runs/teacher16 incomplete"; fin; exit 1; }
[ "$(ls /workspace/avito/xfeat_f5n/*_x.npy 2>/dev/null | wc -l)" = 10 ] || { log "STOP: xfeat_f5n incomplete"; fin; exit 1; }
free=$(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9); [ "${free:-0}" -ge 4 ] || { log "STOP: only ${free} GB free"; fin; exit 1; }
TRAIN=$(ls -d data/compact/train_*_* | tr '\n' ' '); ALL=$(for d in $TRAIN; do printf -- "--train %s " "$d"; done)
SPL=$(for d in $TRAIN; do printf -- "--score-split %s " "$d"; done)
KD() { echo "--amp fp16 --ema 0.999 --distill runs/$1 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 12 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states"; }
COMMON="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --hist-mask 0.15 --mask-aux 1.0"
VN="--i2v-dir runs/multi_clean_tables --i2v-cos 64:192 --xfeat-dir /workspace/avito/xfeat_f5n --xfeat-host --stop-aux 0.3"
HD="--f5-head 64 --f5-head-in static"
HO="--holdout-randp runs/randp --holdout-thr 0.5"
ARM="--attn-embed 8"
run() { gpu=$1; out=$2; seed=$3
  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -I scripts/train_nn.py $ALL $(KD teacher16) $VN $HD $HO $ARM --cross-layers 4 --hist-layers 3 --d 192 $COMMON --seed "$seed" --out "runs/$out" > "runs/$out.log" 2>&1; }
# --- CUDA smoke: two copies at once on GPU 0 (two students per 24 GB GPU in the night) + peak memory
K16S="$(KD teacher16)"; K16S="${K16S/--eval-every 8000/--eval-every 300}"; rm -rf runs/smoke-s38a runs/smoke-s38b
( nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 -l 5 > runs/smoke-s38.mem ) & MON=$!
for x in a b; do CUDA_VISIBLE_DEVICES=0 timeout 1800 .venv/bin/python -I scripts/train_nn.py --train data/compact/train_000_063 $K16S $VN $HD $HO $ARM --max-minutes 3 --cross-layers 4 --hist-layers 3 --d 192 $COMMON --seed 1 --out runs/smoke-s38$x > runs/smoke-s38$x.log 2>&1 & done
for p in $(jobs -p); do [ "$p" = "$MON" ] || wait "$p"; done; kill $MON 2>/dev/null
for x in a b; do python3 -I -c "
import json; j = json.load(open('runs/smoke-s38$x/run.json'))
assert j.get('attn_embed') == 8 and j.get('f5_head') == 64 and j.get('distill') == 'runs/teacher16' and j.get('holdout_randp'), j
print('params', j.get('parameters'))" >> runs/smoke-s38$x.log 2>&1 || { log "STOP: smoke $x failed / wrong arm (runs/smoke-s38$x.log)"; fin; exit 1; }; done
peak=$(sort -n runs/smoke-s38.mem | tail -1)
if [ "${peak:-99999}" -le 23800 ]; then MODE=pair; IDX="0 1 2 3"; else MODE=single; IDX="0 2"; fi
log "smoke OK ($(tail -1 runs/smoke-s38a.log)), peak GPU0 ${peak} MiB with two copies -> MODE=$MODE"
rm -rf runs/smoke-s38a runs/smoke-s38b
touch runs/RELEASE_NEXT; echo "s38 attn-embed started $(date -u +%H:%M)" > runs/RELEASE_NEXT
for i in $IDX; do [ "$i" != "${IDX%% *}" ] && sleep 60; run ${GPUS[$i]} ${R[$i]} ${SEEDS[$i]} & done
wait
TRAINED=(); for i in $IDX; do r=${R[$i]}; TRAINED+=($r)
  log "$r: $(python3 -I -c "import json; j = json.load(open('runs/$r/run.json')); print('snap_val', round(j.get('snap_val', 0), 5), 'attn_embed', j.get('attn_embed'), 'seed', j.get('seed'), 'holdout_feeds', j.get('holdout_feeds'))" 2>/dev/null || echo missing) test_snap $([ -f runs/$r/test_scores_snap.npy ] && echo yes || echo NO)"
done
score() { gpu=$1; r=$2
  [ -e runs/$r-ho ] || CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -I scripts/rescore_nn.py --run runs/$r --snap-states 6 --skip-test --heldout-randp runs/randp $SPL --out runs/$r-ho > runs/$r-ho.log 2>&1; }
if [ "$MODE" = pair ]; then
  score ${GPUS[0]} ${R[0]} & score ${GPUS[2]} ${R[2]} & wait
  score ${GPUS[1]} ${R[1]} & score ${GPUS[3]} ${R[3]} & wait
else
  score ${GPUS[0]} ${R[0]} & score ${GPUS[2]} ${R[2]} & wait
fi
for r in nn-411 nn-412 nn-413 nn-414; do score 0 $r; done      # partners (normally done by s37x v2; skipped if present)
for r in "${TRAINED[@]}"; do [ -d runs/$r-ho ] || log "WARN: no runs/$r-ho"; done
nice -n 19 env OMP_NUM_THREADS=2 .venv/bin/python -I /workspace/agents/main/export_ruler_cache.py ${TRAINED[*]} > runs/s38_export.log 2>&1 \
  && log "export done (${TRAINED[*]})" || log "export FAILED ($(tail -2 runs/s38_export.log | tr '\n' ' ' | cut -c1-160))"
log "free $(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9) GB; ready for pull (${TRAINED[*]})"
t0=$(date +%s)
until [ -f runs/S38_PULLED ]; do
  [ $(( $(date +%s) - t0 )) -ge 5400 ] && { log "no S38_PULLED within 90 min -> release the box"; break; }
  sleep 30
done
fin
