#!/bin/bash
# s62 (23.11 ~15:45 MSK: cheap polish arms instead of the from-scratch s57): POLISH VARIANTS round 3 on
# 411..414 (from their final snapshot states, own seeds, teacher16 KD unless noted), ideas of research_1123 (REPORT.md, "Дополнение 2"):
#   arm E nn-801..804: polish only on the FIRST 3 train days (--until 2026-09-09 → 09-06..08), 2 epochs, eval every 2000 steps
#   arm F nn-811..814: polish only on the LAST 3 train days  (--since 2026-09-17 → 09-17..19), 2 epochs, eval every 2000 steps
#                      (direction F − E = "later data"; old fine-tune pair: val t 1.5, Thursday only)
#   arm A nn-821..824: polish with teacher annealing --distill-anneal-to 0 (KD weight 2 → 0 over the polish; "less teacher at the end")
#   arm S nn-831..834: polish without the stop-item auxiliary loss (--stop-aux 0)
# Read as DIRECTIONS (research_1123 arms_read.py on top of the polished blend; local reader n118 for the ruler / val pairs vs P4 nn-671..674).
# Cost ≈ E 30 + F 30 + A 60 + S 60 min + rescoring 60 min ≈ 4 h ≈ $4.8. Chain: after ${S62_AFTER:-S61} DONE.
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "S62 $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
fin() { echo "S62 DONE" >> runs/s19_markers.log; }
freem() { df -BM --output=avail /workspace | tail -1 | tr -dc 0-9; }
PY=.venv/bin/python
T=/workspace/agents/research_1119/maskruler; EXP=/workspace/agents/main/export_ruler_cache.py
log "armed (pid $$): polish variants round 3 (E first-3-days 801-804, F last-3-days 811-814, A KD-anneal 821-824, S no-stop-aux 831-834), waits for ${S62_AFTER:-S61} DONE"
END=$(date -d "${S62_WAIT_UNTIL:-2026-11-24 08:00 UTC}" +%s)
until grep -q "^${S62_AFTER:-S61} DONE" runs/s19_markers.log && ! pgrep -f "[s]cripts/(train|rescore)_nn.py|[s]core_rulermask" > /dev/null; do
  [ "$(date +%s)" -ge "$END" ] && { log "STOP: ${S62_AFTER:-S61} never finished"; fin; exit 1; }; sleep 60; done
[ "$(md5sum < src/avito/nn.py | cut -c1-8)" = 3dca47ad ] && [ "$(md5sum < scripts/train_nn.py | cut -c1-8)" = 85b890df ] || { log "STOP: unexpected code md5"; fin; exit 1; }
for f in $T/score_rulermask.py $T/export_ruler_cache_masked.py $EXP; do [ -f $f ] || { log "STOP: $f missing"; fin; exit 1; }; done
for r in nn-801 nn-802 nn-803 nn-804 nn-811 nn-812 nn-813 nn-814 nn-821 nn-822 nn-823 nn-824 nn-831 nn-832 nn-833 nn-834; do [ -e runs/$r ] && { log "STOP: runs/$r exists"; fin; exit 1; }; done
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
  [ -n "$ho_runs" ] && { nice -n 19 env OMP_NUM_THREADS=2 $PY -I $EXP $ho_runs > runs/s62_export_$label.log 2>&1 \
    && { log "$label: plain export done ($ho_runs )"; for w in $ho_runs; do rm -rf runs/$w-ho; done; } \
    || log "$label: plain export FAILED ($(tail -1 runs/s62_export_$label.log | cut -c1-150))"; }
  two_at_a_time s_mask $done_runs
  for w in $done_runs; do [ -f runs/$w-hom/run.json ] && hom_runs="$hom_runs $w"; rm -f runs/$w/snap_states.pt; done
  [ -n "$hom_runs" ] && { nice -n 19 env OMP_NUM_THREADS=2 $PY -I $T/export_ruler_cache_masked.py $hom_runs > runs/s62_export_masked_$label.log 2>&1 \
    && { log "$label: masked export done ($hom_runs )"; for w in $hom_runs; do rm -rf runs/$w-hom; done; } \
    || log "$label: masked export FAILED ($(tail -1 runs/s62_export_masked_$label.log | cut -c1-150))"; }
  OK="$OK$done_runs"
  log "$label: rescored, exported, cleaned (free $(freem) MB)"; }
log "arm E (first 3 train days): 801 (411) + 802 (412) on GPU0, 803 (413) + 804 (414) on GPU1"
ft 0 nn-801 nn-411 "--epochs 2 --until 2026-09-09 --eval-every 2000 $KD16" & sleep 60; ft 0 nn-802 nn-412 "--epochs 2 --until 2026-09-09 --eval-every 2000 $KD16" & sleep 60; ft 1 nn-803 nn-413 "--epochs 2 --until 2026-09-09 --eval-every 2000 $KD16" & sleep 60; ft 1 nn-804 nn-414 "--epochs 2 --until 2026-09-09 --eval-every 2000 $KD16" & wait
wave_read E nn-801 nn-802 nn-803 nn-804
log "arm F (last 3 train days): 811 (411) + 812 (412) on GPU0, 813 (413) + 814 (414) on GPU1"
ft 0 nn-811 nn-411 "--epochs 2 --since 2026-09-17 --eval-every 2000 $KD16" & sleep 60; ft 0 nn-812 nn-412 "--epochs 2 --since 2026-09-17 --eval-every 2000 $KD16" & sleep 60; ft 1 nn-813 nn-413 "--epochs 2 --since 2026-09-17 --eval-every 2000 $KD16" & sleep 60; ft 1 nn-814 nn-414 "--epochs 2 --since 2026-09-17 --eval-every 2000 $KD16" & wait
wave_read F nn-811 nn-812 nn-813 nn-814
log "arm A (KD weight annealed 2 -> 0): 821 (411) + 822 (412) on GPU0, 823 (413) + 824 (414) on GPU1"
ft 0 nn-821 nn-411 "--epochs 2 $KD16 --distill-anneal-to 0.0" & sleep 60; ft 0 nn-822 nn-412 "--epochs 2 $KD16 --distill-anneal-to 0.0" & sleep 60; ft 1 nn-823 nn-413 "--epochs 2 $KD16 --distill-anneal-to 0.0" & sleep 60; ft 1 nn-824 nn-414 "--epochs 2 $KD16 --distill-anneal-to 0.0" & wait
wave_read A nn-821 nn-822 nn-823 nn-824
log "arm S (no stop-aux): 831 (411) + 832 (412) on GPU0, 833 (413) + 834 (414) on GPU1"
ft 0 nn-831 nn-411 "--epochs 2 $KD16 --stop-aux 0" & sleep 60; ft 0 nn-832 nn-412 "--epochs 2 $KD16 --stop-aux 0" & sleep 60; ft 1 nn-833 nn-413 "--epochs 2 $KD16 --stop-aux 0" & sleep 60; ft 1 nn-834 nn-414 "--epochs 2 $KD16 --stop-aux 0" & wait
wave_read S nn-831 nn-832 nn-833 nn-834
rm -rf runs/nn-411-last runs/nn-412-last runs/nn-413-last runs/nn-414-last
log "free $(freem) MB; ready for pull ($OK )"
t0=$(date +%s)
until [ -f runs/S62_PULLED ]; do [ $(( $(date +%s) - t0 )) -ge 3600 ] && { log "no S62_PULLED within 60 min -> go on"; break; }; sleep 30; done
fin
