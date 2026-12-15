#!/bin/bash
# s65 (23.11 ~18:45 MSK: between s63 and s64): two almost-free arms proposed by research_1123 (REPORT.md,
# "Дополнение 4"), read as DIRECTIONS (arms_read.py) against P4 = s55 polish nn-671..674:
#   arm V nn-871..874: fine-tune ONLY on the EVEN val feeds (hivaze's val fine-tune analog), from the polished bench members nn-671..674
#                      (restored to the box 23.11 from the local md5-identical copies): --since 2026-09-21 (no train feed) --mix-val-even 1
#                      --polish --epochs 4 --lr 5e-5 --ema 0.99 --eval-every 16 (≈ 228 steps); judge on the ODD val half + both rulers
#   arm D nn-881..884: polish ONLY on randomized train feeds (--feed-p-dir runs/randp --feed-p-min 0.5, ≈ 66K feeds), 2 epochs (≤ 2 passes over
#                      the pool: hivaze's overdose crashed val 0.391 → 0.364; research_1123 'Дополнение 5'), from the final snapshot states of
#                      nn-411..414, eval every 150 steps; judge on the rulers (same population) + val
# Original code (no patch). Cost ≈ V 10 min + D 45 min + rescoring 40 min ≈ 1.6 h ≈ $1.9. Chain: after ${S65_AFTER:-S63} DONE; s64 waits for S65.
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "S65 $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
fin() { echo "S65 DONE" >> runs/s19_markers.log; }
freem() { df -BM --output=avail /workspace | tail -1 | tr -dc 0-9; }
PY=.venv/bin/python
T=/workspace/agents/research_1119/maskruler; EXP=/workspace/agents/main/export_ruler_cache.py
log "armed (pid $$): arms V (val-only fine-tune 871-874 from nn-671..674) and D (randomized-feeds polish 881-884), waits for ${S65_AFTER:-S63} DONE"
END=$(date -d "${S65_WAIT_UNTIL:-2026-11-24 07:00 UTC}" +%s)
until grep -q "^${S65_AFTER:-S63} DONE" runs/s19_markers.log && ! pgrep -f "[s]cripts/(train|rescore)_nn.py|[t]rain_nn_hv.py|[s]core_rulermask" > /dev/null; do
  [ "$(date +%s)" -ge "$END" ] && { log "STOP: ${S65_AFTER:-S63} never finished"; fin; exit 1; }; sleep 60; done
[ "$(md5sum < src/avito/nn.py | cut -c1-8)" = 3dca47ad ] && [ "$(md5sum < scripts/train_nn.py | cut -c1-8)" = 85b890df ] || { log "STOP: unexpected code md5"; fin; exit 1; }
for f in $T/score_rulermask.py $T/export_ruler_cache_masked.py $EXP; do [ -f $f ] || { log "STOP: $f missing"; fin; exit 1; }; done
for b in nn-671 nn-672 nn-673 nn-674; do [ -f runs/$b/model.pt ] && [ -f runs/$b/run.json ] || { log "STOP: runs/$b (bench polish member) missing"; fin; exit 1; }; done
for r in nn-871 nn-872 nn-873 nn-874 nn-881 nn-882 nn-883 nn-884; do [ -e runs/$r ] && { log "STOP: runs/$r exists"; fin; exit 1; }; done
free=$(freem); [ "${free:-0}" -ge 4000 ] || { log "STOP: only ${free} MB free"; fin; exit 1; }
for b in nn-411 nn-412 nn-413 nn-414; do
  [ -f runs/$b/snap_states.pt ] || { log "STOP: runs/$b/snap_states.pt missing"; fin; exit 1; }
  mkdir -p runs/$b-last && cp runs/$b/run.json runs/$b-last/run.json
  $PY -I -c "import torch; s = torch.load('runs/$b/snap_states.pt', map_location='cpu', weights_only=True); torch.save(s[-1], 'runs/$b-last/model.pt'); print(len(s))" \
    > runs/$b-last/extract.log 2>&1 || { log "STOP: could not extract the last state of $b"; fin; exit 1; }
done
log "init dirs ready (last snapshot state of nn-411..414)"
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
SPL=$(for d in data/compact/train_*_*; do printf -- "--score-split %s " "$d"; done)
BASE="--amp fp16 --ema 0.999 --eval-every 8000 --lr 1e-4 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states"
KD16="--distill runs/teacher16 --distill-form softmax --distill-weight 2.0"
COMMON="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --mask-aux 1.0 --hist-mask 0.15"
VN="--i2v-dir runs/multi_clean_tables --i2v-cos 64:192 --xfeat-dir /workspace/avito/xfeat_f5n --xfeat-host --stop-aux 0.3"
HD="--f5-head 64 --f5-head-in static"
HO="--holdout-randp runs/randp --holdout-thr 0.5"
declare -A SEED=([nn-411]=3101 [nn-412]=3102 [nn-413]=3103 [nn-414]=3104)
ft() { local gpu=$1 out=$2 base=$3 extra=$4
  CUDA_VISIBLE_DEVICES=$gpu $PY -I scripts/train_nn.py $ALL $BASE $VN $HD $HO $COMMON $extra --polish --init runs/$base-last --seed "${SEED[$base]}" \
    --out "runs/$out" > "runs/$out.log" 2>&1; }
ftv() { local gpu=$1 out=$2 init=$3 seed=$4
  CUDA_VISIBLE_DEVICES=$gpu $PY -I scripts/train_nn.py --train data/compact/train_000_063 --since 2026-09-21 --mix-val-even 1 \
    --amp fp16 --ema 0.99 --eval-every 16 --lr 5e-5 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states $KD16 $VN $HD $HO $COMMON \
    --polish --epochs 4 --init runs/$init --seed "$seed" --out "runs/$out" > "runs/$out.log" 2>&1; }
s_plain() { local gpu=$1 run=$2
  CUDA_VISIBLE_DEVICES=$gpu $PY -I scripts/rescore_nn.py --run runs/$run --snap-states 6 --skip-test --heldout-randp runs/randp $SPL --out runs/$run-ho > runs/$run-ho.log 2>&1; }
s_mask() { local gpu=$1 run=$2
  CUDA_VISIBLE_DEVICES=$gpu $PY -I $T/score_rulermask.py -- --run runs/$run --snap-states 6 --skip-test --heldout-randp runs/randp $SPL --out runs/$run-hom > runs/$run-hom.log 2>&1; }
two_at_a_time() { local fn=$1; shift
  while [ $# -gt 0 ]; do $fn 0 $1 & [ $# -gt 1 ] && $fn 1 $2 & wait; shift; [ $# -gt 0 ] && shift; done; }
OK=""
wave_read() { local label=$1; shift; local done_runs="" ho_runs="" hom_runs="" w
  for w in "$@"; do
    if [ -f runs/$w/val_scores_snap.npy ]; then done_runs="$done_runs $w"
      log "$w: $($PY -I -c "import json; j = json.load(open('runs/$w/run.json')); print('snap_val', round(j.get('snap_val', 0), 5), 'polish', j.get('polish'), 'epochs', j.get('epochs'), 'distill', j.get('distill'), 'init', j.get('init'))" 2>/dev/null)"
    else log "WARN: $w did not finish ($(tail -1 runs/$w.log | cut -c1-120))"; fi
  done
  [ -n "$done_runs" ] || return 0
  two_at_a_time s_plain $done_runs
  for w in $done_runs; do [ -f runs/$w-ho/run.json ] && ho_runs="$ho_runs $w"; done
  [ -n "$ho_runs" ] && { nice -n 19 env OMP_NUM_THREADS=2 $PY -I $EXP $ho_runs > runs/s65_export_$label.log 2>&1 \
    && { log "$label: plain export done ($ho_runs )"; for w in $ho_runs; do rm -rf runs/$w-ho; done; } \
    || log "$label: plain export FAILED ($(tail -1 runs/s65_export_$label.log | cut -c1-150))"; }
  two_at_a_time s_mask $done_runs
  for w in $done_runs; do [ -f runs/$w-hom/run.json ] && hom_runs="$hom_runs $w"; rm -f runs/$w/snap_states.pt; done
  [ -n "$hom_runs" ] && { nice -n 19 env OMP_NUM_THREADS=2 $PY -I $T/export_ruler_cache_masked.py $hom_runs > runs/s65_export_masked_$label.log 2>&1 \
    && { log "$label: masked export done ($hom_runs )"; for w in $hom_runs; do rm -rf runs/$w-hom; done; } \
    || log "$label: masked export FAILED ($(tail -1 runs/s65_export_masked_$label.log | cut -c1-150))"; }
  OK="$OK$done_runs"
  log "$label: rescored, exported, cleaned (free $(freem) MB)"; }
log "arm V (val-even-only fine-tune of the polished bench members, 4 epochs ≈ 228 steps): 871 (671) + 872 (672) on GPU0, 873 (673) + 874 (674) on GPU1"
ftv 0 nn-871 nn-671 3101 & sleep 30; ftv 0 nn-872 nn-672 3102 & sleep 30; ftv 1 nn-873 nn-673 3103 & sleep 30; ftv 1 nn-874 nn-674 3104 & wait
wave_read V nn-871 nn-872 nn-873 nn-874
log "arm D (polish on randomized train feeds only, 2 epochs = 2 passes): 881 (411) + 882 (412) on GPU0, 883 (413) + 884 (414) on GPU1"
ft 0 nn-881 nn-411 "--epochs 2 --eval-every 150 $KD16 --feed-p-dir runs/randp --feed-p-min 0.5" & sleep 60; ft 0 nn-882 nn-412 "--epochs 2 --eval-every 150 $KD16 --feed-p-dir runs/randp --feed-p-min 0.5" & sleep 60; ft 1 nn-883 nn-413 "--epochs 2 --eval-every 150 $KD16 --feed-p-dir runs/randp --feed-p-min 0.5" & sleep 60; ft 1 nn-884 nn-414 "--epochs 2 --eval-every 150 $KD16 --feed-p-dir runs/randp --feed-p-min 0.5" & wait
wave_read D nn-881 nn-882 nn-883 nn-884
rm -rf runs/nn-411-last runs/nn-412-last runs/nn-413-last runs/nn-414-last
log "free $(freem) MB; ready for pull ($OK )"
t0=$(date +%s)
until [ -f runs/S65_PULLED ]; do [ $(( $(date +%s) - t0 )) -ge 3600 ] && { log "no S65_PULLED within 60 min -> go on"; break; }; sleep 30; done
fin
