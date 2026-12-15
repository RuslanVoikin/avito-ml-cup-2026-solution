#!/bin/bash
# s27h — MIXED night plan (2026-11-16 ~18:35 MSK): replaces jobs/s27_f5x.sh.
# Phase 1 (at once): plain f5 + stop students on the nn-254 recipe, seed 2301: nn-291 teacher16 (GPU 0), nn-293 teacher15 (GPU 1).
# Phase 2: wait for the f5-HEAD patch (KD-decoupled f5 head, f5 columns out of the main path; proxy +0.0011 over
#   plain KD) staged in /workspace/stage_s27h with MD5SUMS and READY (READY's first line = the extra flags of the head arm). If it is
#   READY by HEAD_DEADLINE: swap in its nn.py / train_nn.py (running processes keep their loaded code), CUDA smoke, then nn-292 =
#   teacher16 + head (GPU 1), nn-294 = teacher15 + head (GPU 0). Otherwise the old C arm: nn-292 / 294 = --cold-adapter 2 + --i2v-age-mask.
# Read-outs: head (or adapter) pairs 291->292, 293->294; teacher15 pairs 291->293, 292->294. Markers "S27"; ends with the same
# "CHAIN27 DONE" written by jobs/s24_chain27h.sh, so jobs/s24_chain28.sh (valmask) and the local n70 builder work unchanged.
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "S27 $*" >> runs/s19_markers.log; }
HEAD_DEADLINE=$(date -d "2026-11-16 19:00 UTC" +%s)
pgrep -f "[s]cripts/train_nn.py" > /dev/null && { log "STOP: a train_nn.py is running"; exit 1; }
[ "$(ls runs/teacher15/train_*_scores.npy 2>/dev/null | wc -l)" = 8 ] || { log "STOP: runs/teacher15 train scores incomplete"; exit 1; }
[ "$(ls /workspace/avito/xfeat_f5r/*_x.npy 2>/dev/null | wc -l)" = 10 ] || { log "STOP: xfeat_f5r incomplete"; exit 1; }
TRAIN=$(ls -d data/compact/train_*_* | tr '\n' ' '); ALL=$(for d in $TRAIN; do printf -- "--train %s " "$d"; done)
K="--amp fp16 --ema 0.999 --distill runs/teacher16 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 12 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states"
K15="${K/runs\/teacher16/runs/teacher15}"
COMMON="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --hist-mask 0.15 --mask-aux 1.0"
V0="--i2v-dir runs/multi_clean_tables --i2v-cos 64:192 --xfeat-dir /workspace/avito/xfeat_f5r --xfeat-host --stop-aux 0.3"
CA="--cold-adapter 2 --i2v-age-mask 0.009,0.025,0.50,0.88"
run() { gpu=$1; out=$2; seed=$3; kk=$4; shift 4
  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -I scripts/train_nn.py $ALL $kk "$@" --cross-layers 4 --hist-layers 3 --d 192 $COMMON --seed "$seed" --out "runs/$out" > "runs/$out.log" 2>&1; }
log "start (mixed plan): phase 1 nn-291 t16 / nn-293 t15 (plain f5 + stop, seed 2301); phase 2 waits for the f5-head patch until $(date -d @$HEAD_DEADLINE -u +%H:%M) UTC"
[ -e runs/nn-291 ] || run 0 nn-291 2301 "$K" $V0 &
sleep 60; [ -e runs/nn-293 ] || run 1 nn-293 2301 "$K15" $V0 &
STAGE=/workspace/stage_s27h; ARM="$CA"; ARMNAME="cold adapter + age mask"
until [ -f "$STAGE/READY" ] || [ "$(date +%s)" -ge "$HEAD_DEADLINE" ]; do sleep 60; done
if [ -f "$STAGE/READY" ] && (cd "$STAGE" && md5sum -c --quiet MD5SUMS); then
  for f in src/avito/nn.py scripts/train_nn.py; do cp "$STAGE/$f" "$f.new" && mv "$f.new" "$f"; done
  HEADFLAGS=$(head -1 "$STAGE/READY")
  log "f5-head code in place ($(md5sum src/avito/nn.py scripts/train_nn.py | awk '{print $1}' | cut -c1-8 | tr '\n' ' ')); arm flags: $HEADFLAGS"
  KS="${K/--eval-every 8000/--eval-every 300}"; rm -rf runs/smoke-s27h
  if CUDA_VISIBLE_DEVICES=1 timeout 1800 .venv/bin/python -I scripts/train_nn.py --train data/compact/train_000_063 $KS $V0 $HEADFLAGS --max-minutes 3 --cross-layers 4 --hist-layers 3 --d 192 $COMMON --seed 1 --out runs/smoke-s27h > runs/smoke-s27h.log 2>&1; then
    ARM="$HEADFLAGS"; ARMNAME="f5 head"; log "f5-head CUDA smoke OK"
  else
    log "f5-head CUDA smoke FAILED (runs/smoke-s27h.log) -> phase 2 falls back to the cold adapter + age mask"
    for f in src/avito/nn.py scripts/train_nn.py; do cp "/workspace/stage_s27/$f" "$f.new" && mv "$f.new" "$f"; done
  fi
  rm -rf runs/smoke-s27h
else
  log "f5-head patch not READY (or md5 fail) by the deadline -> phase 2 = cold adapter + age mask"
fi
log "phase 2: nn-292 t16 + $ARMNAME (GPU 1), nn-294 t15 + $ARMNAME (GPU 0), seed 2301"
[ -e runs/nn-292 ] || run 1 nn-292 2301 "$K" $V0 $ARM &
sleep 60; [ -e runs/nn-294 ] || run 0 nn-294 2301 "$K15" $V0 $ARM &
wait
R=runs/proposals/r25_pair_readout.py; P=runs/proposals/pair_pc_split.py
AP="--pair runs/nn-291/val_scores_snap.npy,runs/nn-292/val_scores_snap.npy --pair runs/nn-293/val_scores_snap.npy,runs/nn-294/val_scores_snap.npy"
TP="--pair runs/nn-291/val_scores_snap.npy,runs/nn-293/val_scores_snap.npy --pair runs/nn-292/val_scores_snap.npy,runs/nn-294/val_scores_snap.npy"
.venv/bin/python -I $R data/compact/val --name arm2 $AP > runs/s27_arm2_readout.txt 2>&1; .venv/bin/python -I $P --name arm2 $AP >> runs/s27_arm2_readout.txt 2>&1
.venv/bin/python -I $R data/compact/val --name teacher15 $TP > runs/s27_teacher15_readout.txt 2>&1; .venv/bin/python -I $P --name teacher15 $TP >> runs/s27_teacher15_readout.txt 2>&1
log "arm 2 ($ARMNAME) read-out: $(grep -o '^verdict: .*' runs/s27_arm2_readout.txt | tail -1)"
log "teacher15 read-out: $(grep -o '^verdict: .*' runs/s27_teacher15_readout.txt | tail -1)"
for r in nn-291 nn-292 nn-293 nn-294; do
  log "$r snapshot: $(python3 -I -c "import json; j = json.load(open('runs/$r/run.json')); print(round(j.get('snap_val', 0), 5))" 2>/dev/null || echo missing)"
done
log DONE
