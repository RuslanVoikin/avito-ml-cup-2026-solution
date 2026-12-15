#!/bin/bash
# Second exposure-view family (2026-11-14): runs ONLY if the exposure pair
# read-out (runs/expaud_pair_readout.txt) is "supported" AND its pooled NDCG gain is >= +0.0005 (a real gain, not just a
# significant sliver). Chained by jobs/s21_chain.sh after the night family. N students (default 2, one per GPU, ~5.5 h,
# fits the credit left after the night; N=4: two per GPU, ~8.5 h)
# with the twins' inputs (multi + exposure audience + skip-gram co-exposure, --i2v-flags 3, --i2v-cos 64:192,192:320),
# teacher-16, seeds 1401..1404, two per GPU, plus EXTRA = the v4 factors that were supported (e.g. "--stop-aux 0.3",
# "--xfeat-dir runs/randp"), and --end-by-page if its read-out was supported. Markers "EXPFAM2 ...".
#   EXTRA="..." setsid nohup bash jobs/s21_expfam2.sh > runs/s21_expfam2.out 2>&1 < /dev/null &
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "EXPFAM2 $*" >> runs/s19_markers.log; }
V=$(grep -o "^verdict: .*" runs/expaud_pair_readout.txt 2>/dev/null | tail -1)
GAIN=$(echo "$V" | sed -n 's/^verdict: supported (log-rank t [^,]*, NDCG \([-+0-9.]*\)).*/\1/p')
[ -n "$GAIN" ] && python3 -c "import sys; sys.exit(0 if float('$GAIN') >= 0.0005 else 1)" || { log "not run: pair read-out '${V:-missing}' (needs supported and NDCG >= +0.0005)"; exit 0; }
for t in multi_clean_tables expaud_tables sgns_tables; do [ "$(ls runs/$t/*_i2v.npz 2>/dev/null | wc -l)" = 10 ] || { log "STOP: runs/$t incomplete"; exit 1; }; done
EBP=""; grep -q "^verdict: supported" runs/t16_end_by_page_readout.txt 2>/dev/null && EBP="--end-by-page"
EXTRA=${EXTRA:-}
TRAIN=$(ls -d data/compact/train_*_* | tr '\n' ' ')
ALL=$(for d in $TRAIN; do printf -- "--train %s " "$d"; done)
K="--amp fp16 --ema 0.999 --distill runs/teacher16 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 12 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states"
COMMON="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --hist-mask 0.15 --mask-aux 1.0"
VIEWS="--i2v-dir runs/multi_clean_tables,runs/expaud_tables,runs/sgns_tables --i2v-flags 3 --i2v-cos 64:192,192:320"
student() {  # student <gpu> <out> <seed>
  CUDA_VISIBLE_DEVICES=$1 .venv/bin/python -I scripts/train_nn.py $ALL $K $VIEWS --cross-layers 4 --hist-layers 3 --d 192 $COMMON $EBP $EXTRA --seed "$3" --out "runs/$2" > "runs/$2.log" 2>&1
}
finished() { python3 -c "import json,sys; sys.exit(0 if json.load(open('runs/$1/run.json')).get('snap_val') else 1)" 2>/dev/null; }
N=${N:-2}
SPECS=("nn-205 1401" "nn-206 1402" "nn-207 1403" "nn-208 1404"); SPECS=("${SPECS[@]:0:$N}")
log "starting ${N} students (pair gain $GAIN; ${EBP:-no end-by-page}; extra: ${EXTRA:-none})"
gpu=0
for spec in "${SPECS[@]}"; do
  set -- $spec
  [ -e "runs/$1" ] || student $gpu "$1" "$2" &
  gpu=$((1 - gpu)); sleep 60
done
wait
gpu=0
for spec in "${SPECS[@]}"; do  # failed students (e.g. OOM at two per GPU): one per GPU
  set -- $spec
  finished "$1" && continue
  log "$1 did not finish: re-run alone on GPU $gpu"
  rm -rf "runs/$1"; mv -f "runs/$1.log" "runs/$1.failed.log" 2>/dev/null
  student $gpu "$1" "$2" &
  gpu=$((1 - gpu)); [ "$gpu" = 0 ] && wait
done
wait
for spec in "${SPECS[@]}"; do
  r=${spec%% *}
  log "$r: $(python3 -c "import json; j = json.load(open('runs/$r/run.json')); print('snap', round(j.get('snap_val', 0), 5), 'a', round(j.get('snap_val_a', 0), 5), 'b', round(j.get('snap_val_b', 0), 5))" 2>/dev/null || echo missing)"
done
log DONE
