#!/bin/bash
# Night family after the exposure-view pair (2026-11-14, v4 ~11:00 UTC; v5 ~17:30 UTC: without a supported pair
# the base is the multi tables + --i2v-cos 64:192 = explicit cos(user, real audience), which post-hoc adds +0.00025 over
# Brich+nbr (runs/blend-55) because the students under-use it). Runs ALWAYS: the box is not stopped
# between jobs because a restart may not get its GPUs back, so idle GPUs cost the same as busy ones. With the twins' inputs
# (multi + exposure audience + skip-gram co-exposure, --i2v-flags 3, --i2v-cos 64:192,192:320) if the pair read-out is
# "supported", else on the multi tables only. 2 x 2 over two levers, ONE seed (1301), teacher-16, two per GPU:
#   stop-item auxiliary  --stop-aux 0.3 (round-15 leftover; GBDT proxy +0.0017 +- 0.0014)
#   explicit cos         --i2v-cos 64:192 (,192:320 with the exposure views) = cos(user embedding, audience) as inputs (v6,
#                        11-14 ~18:00 UTC: replaces the domain flag, "probably redundant for the NN" since round 17; the post-hoc
#                        user ~ audience term adds +0.00025 over Brich+nbr, the students under-use it, short histories most)
# f5 dynamics as NN inputs (runs/f5dyn, v3) dropped: train later-appearance share 0.30 vs val 0.11 / private 0.15, short-up
# 2x denser in train, and the extra shape is reachable post-hoc on test-like val (rich f5 term, +0.0005 over the rule).
# nn-201 (-, -), nn-202 (stop, -), nn-203 (-, cos), nn-204 (stop, cos). Read-outs (r25): stop = 201->202, 203->204;
# cos = 201->203, 202->204 (runs/cos_readout.txt). Markers "EXPFAM ...".
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "EXPFAM $*" >> runs/s19_markers.log; }
log "armed v6 (waits for the pair; runs whatever its verdict; 2 x 2 stop-aux x explicit cos(user, audience))"
until grep -q -E "^EXPAUD (DONE|FAILED|not run|STOP)" runs/s19_markers.log; do sleep 60; done
V=$(grep -o "^verdict: .*" runs/expaud_pair_readout.txt 2>/dev/null | tail -1)
case "$V" in
  "verdict: supported"*) VIEWS="--i2v-dir runs/multi_clean_tables,runs/expaud_tables,runs/sgns_tables --i2v-flags 3"; COS="--i2v-cos 64:192,192:320"; VTAG="exposure views" ;;
  *) VIEWS="--i2v-dir runs/multi_clean_tables"; COS="--i2v-cos 64:192"; VTAG="multi tables only (pair: ${V:-missing})" ;;
esac
EBP=""; case "$(grep -o "^verdict: .*" runs/t16_end_by_page_readout.txt | tail -1)" in "verdict: supported"*) EBP="--end-by-page" ;; esac
TRAIN=$(ls -d data/compact/train_*_* | tr '\n' ' ')
ALL=$(for d in $TRAIN; do printf -- "--train %s " "$d"; done)
K="--amp fp16 --ema 0.999 --distill runs/teacher16 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 12 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states"
COMMON="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --hist-mask 0.15 --mask-aux 1.0"
student() {  # student <gpu> <out> [extra options]
  gpu=$1; out=$2; shift 2
  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -I scripts/train_nn.py $ALL $K $VIEWS --cross-layers 4 --hist-layers 3 --d 192 $COMMON $EBP "$@" --seed 1301 --out "runs/$out" > "runs/$out.log" 2>&1
}
finished() { python3 -c "import json,sys; sys.exit(0 if json.load(open('runs/$1/run.json')).get('snap_val') else 1)" 2>/dev/null; }
retry_failed() {  # students without snap_val (e.g. an OOM at two per GPU) are re-run one per GPU
  todo=(); for spec in "$@"; do finished "${spec%%::*}" || todo+=("$spec"); done
  [ ${#todo[@]} = 0 ] && return
  log "re-running one per GPU after a failed first wave: ${todo[*]%%::*}"
  gpu=0
  for spec in "${todo[@]}"; do
    name=${spec%%::*}; opts=${spec#*::}; rm -rf "runs/$name"; mv -f "runs/$name.log" "runs/$name.failed.log" 2>/dev/null
    student $gpu "$name" $opts &
    gpu=$((1 - gpu)); [ "$gpu" = 0 ] && wait
  done
  wait
}
STOP="--stop-aux 0.3"
# 3-minute CUDA smoke of the full option set (views + stop-aux + cos); if it fails, the cos arms are dropped (nn-203 / nn-204
# then run without it = two extra stop-aux seeds would be a waste -> they are skipped and the night ends after nn-201 / nn-202)
KS="${K/--eval-every 8000/--eval-every 300}"; rm -rf runs/smoke-expfam
if CUDA_VISIBLE_DEVICES=0 timeout 1800 .venv/bin/python -I scripts/train_nn.py --train data/compact/train_000_063 $KS $VIEWS $COS --max-minutes 3 \
     --cross-layers 4 --hist-layers 3 --d 192 $COMMON $EBP $STOP --seed 1 --out runs/smoke-expfam > runs/smoke-expfam.log 2>&1; then
  log "smoke OK ($VIEWS $COS + stop-aux)"; COS_OK=1
else log "smoke with $COS FAILED (runs/smoke-expfam.log) -> only nn-201 / nn-202"; COS_OK=0; fi
rm -rf runs/smoke-expfam
log "starting nn-201..204 = 2 x 2 stop-aux x explicit cos ($COS), seed 1301, $VTAG (${EBP:-no end-by-page})"
[ -e runs/nn-201 ] || student 0 nn-201 &
sleep 60; [ -e runs/nn-202 ] || student 1 nn-202 $STOP &
if [ "$COS_OK" = 1 ]; then
  sleep 60; [ -e runs/nn-203 ] || student 0 nn-203 $COS &
  sleep 60; [ -e runs/nn-204 ] || student 1 nn-204 $STOP $COS &
fi
wait
if [ "$COS_OK" = 1 ]; then retry_failed "nn-201::" "nn-202::$STOP" "nn-203::$COS" "nn-204::$STOP $COS"; else retry_failed "nn-201::" "nn-202::$STOP"; fi
if [ "$COS_OK" = 1 ]; then
  .venv/bin/python -I runs/proposals/r25_pair_readout.py data/compact/val --name stop-aux --pair runs/nn-201/val_scores_snap.npy,runs/nn-202/val_scores_snap.npy --pair runs/nn-203/val_scores_snap.npy,runs/nn-204/val_scores_snap.npy > runs/stop_aux_readout.txt 2>&1
else
  .venv/bin/python -I runs/proposals/r25_pair_readout.py data/compact/val --name stop-aux --pair runs/nn-201/val_scores_snap.npy,runs/nn-202/val_scores_snap.npy > runs/stop_aux_readout.txt 2>&1
fi
[ "$COS_OK" = 1 ] && .venv/bin/python -I runs/proposals/r25_pair_readout.py data/compact/val --name cos --pair runs/nn-201/val_scores_snap.npy,runs/nn-203/val_scores_snap.npy --pair runs/nn-202/val_scores_snap.npy,runs/nn-204/val_scores_snap.npy > runs/cos_readout.txt 2>&1
log "stop-aux read-out: $(grep -o '^verdict: .*' runs/stop_aux_readout.txt | tail -1)"
log "cos read-out: $(grep -o '^verdict: .*' runs/cos_readout.txt 2>/dev/null | tail -1)"
log DONE
