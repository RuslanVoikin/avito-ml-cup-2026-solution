#!/bin/bash
# s53 DRAFT (2026-11-22 ~17:45 MSK; NOT ARMED): lineage-B FOUNDER DIAGNOSIS PILOT.
# Why: the s50 stage-A founders nn-601..604 (label-only, S31 recipe without SSL, half data, hold-out) sit at val 0.370-0.372 from epoch 0
#   on and their train loss is flat too, while label-only nets of the past (d128, old inputs, no SSL, full data, 4 ep: nn-49 / 50 / 54)
#   climbed every epoch to 0.380-0.383 (0.3736 at 24K steps). So something in the new config stalls label-only training.
# Suspects (label-only specific; under KD the dense KD term, weight 2.0, dominates them):
#   (1) --stop-aux 0.3: a softmax CE that ranks the last displayed NON-contact first on relevance_base; with --f5-head the head takes the
#       easy (f5) part of the label signal and the base network is left with the label residual + the stop-aux (aux domination, MetaBalance);
#   (2) the f5 head itself (absorbs the label signal); (3) no SSL; (4) half data + hold-out / the new inputs and capacity.
# Design: 4 label-only runs on half A (= nn-601's data), seed 2701 (= nn-601), the SAME 12-epoch schedule as nn-601 (identical lr per step),
#   evals every 8000 steps (matched to nn-601's log), stopped by --max-minutes 45 (~3.5 epochs; the SSL arm ~2.3), no snapshot states:
#     nn-6p1 (GPU0): B1 - stop-aux                                     -> tests (1)
#     nn-6p2 (GPU0): B1 - stop-aux - f5 head (xfeat_f5n columns in the main numeric input)   -> (2) given (1)
#     nn-6p3 (GPU1): B1 - stop-aux + SSL (--hist-mask 0.15 --mask-aux 1.0 --mask-separate)  -> (3) given (1)
#     nn-6p4 (GPU1): control = old label-only architecture (d128, cross 2 / hist 1, item-MLP 4x3, cross-head 2), NO vectors / xfeat / head /
#                    stop-aux, half A + hold-out, same schedule -> separates "half data + hold-out" from "new config"
# Pre-registered read (local jobs/local/n105_s53_read.sh): an arm "climbs" if its val at the last common eval is >= nn-601 + 0.004 at the
#   same step, or it gains >= +0.004 from its first eval; the founder fix = the cheapest climbing arm. If only the control climbs -> the new
#   inputs / capacity break label-only training (founders v2 = old architecture + vectors added one by one); if nothing climbs -> half data +
#   hold-out is the cause (founders need full data -> no cross-fitting -> lineage B closed).
# Cost ~ 45 min training + ~5 min scoring ~ 50 min x $1.196/h ~ $1.0. No follow-up job: afterwards the finalizer stops the box (storage).
# ARMING (only):
#   scp jobs/s53_lb_pilot_draft.sh avito:/workspace/avito/jobs/s24_s53.sh   (the s24_ prefix keeps the finalizer from treating the box as idle)
#   on the box: cd /workspace/avito && setsid -f nohup bash jobs/s24_s53.sh > runs/s24_s53.out 2>&1 < /dev/null
#   it waits for "S50 DONE" (gate A failed or the chain ended) and no train / rescore process.
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "S53 $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
fin() { echo "S53 DONE" >> runs/s19_markers.log; }
PY=.venv/bin/python
log "armed (pid $$): lineage-B founder pilot (4 label-only arms on half A, 45 min each); waits for S50 DONE"
END=$(date -d "2026-11-23 06:00 UTC" +%s)
until grep -q "^S50 DONE" runs/s19_markers.log && ! pgrep -f "[s]cripts/(train|rescore)_nn.py" > /dev/null; do
  [ "$(date +%s)" -ge "$END" ] && { log "STOP: S50 never finished"; fin; exit 1; }; sleep 60; done
[ "$(md5sum < src/avito/nn.py | cut -c1-8)" = 3dca47ad ] && [ "$(md5sum < scripts/train_nn.py | cut -c1-8)" = 85b890df ] \
  || { log "STOP: unexpected code md5"; fin; exit 1; }
for r in nn-6p1 nn-6p2 nn-6p3 nn-6p4; do [ -e runs/$r ] && { log "STOP: runs/$r exists"; fin; exit 1; }; done
[ "$(ls runs/randp/train_*_randp.npy 2>/dev/null | wc -l)" = 8 ] || { log "STOP: runs/randp incomplete"; fin; exit 1; }
[ "$(ls /workspace/avito/xfeat_f5n/*_x.npy 2>/dev/null | wc -l)" = 10 ] || { log "STOP: xfeat_f5n incomplete"; fin; exit 1; }
[ -d runs/multi_clean_tables ] || { log "STOP: tables missing"; fin; exit 1; }
free=$(df -BM --output=avail /workspace | tail -1 | tr -dc 0-9); [ "${free:-0}" -ge 1200 ] || { log "STOP: only ${free} MB free"; fin; exit 1; }
HA=(data/compact/train_000_063 data/compact/train_064_127 data/compact/train_128_191 data/compact/train_192_255)
TR=$(for d in "${HA[@]}"; do printf -- "--train %s " "$d"; done)
RUNO="--amp fp16 --ema 0.999 --eval-every 8000 --epochs 12 --fast --end-bias --max-minutes 45"
ARCH="--fp32-head --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --cross-layers 4 --hist-layers 3 --d 192"
VEC="--i2v-dir runs/multi_clean_tables --i2v-cos 64:192 --xfeat-dir /workspace/avito/xfeat_f5n --xfeat-host"
HD="--f5-head 64 --f5-head-in static"
HO="--holdout-randp runs/randp --holdout-thr 0.5"
OLD="--item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --d 128 --cross-layers 2 --hist-layers 1"
run() { gpu=$1; out=$2; shift 2
  CUDA_VISIBLE_DEVICES=$gpu $PY -I scripts/train_nn.py $TR $RUNO "$@" $HO --seed 2701 --out "runs/$out" > "runs/$out.log" 2>&1; }
log "start: nn-6p1 (-stop) + nn-6p2 (-stop -head) on GPU0, nn-6p3 (-stop +SSL) + nn-6p4 (old arch, no new inputs) on GPU1"
run 0 nn-6p1 $ARCH --hist-mask 0 $VEC $HD &
sleep 90
run 0 nn-6p2 $ARCH --hist-mask 0 $VEC &
run 1 nn-6p3 $ARCH --hist-mask 0.15 --mask-aux 1.0 --mask-separate $VEC $HD &
sleep 90
run 1 nn-6p4 $OLD &
wait
for r in nn-6p1 nn-6p2 nn-6p3 nn-6p4; do
  log "$r: $($PY -I -c "
import json
v = [json.loads(l) for l in open('runs/$r.log') if l.startswith('{') and '\"val\"' in l]
print(' '.join(f\"{d['step']}:{d['val']:.4f}\" for d in v))" 2>/dev/null | tail -c 300)"
done
log "free $(df -BM --output=avail /workspace | tail -1 | tr -dc 0-9) MB; pilot over (read: jobs/local/n105_s53_read.sh)"
fin
