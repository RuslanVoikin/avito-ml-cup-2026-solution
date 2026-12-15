#!/bin/bash
# s59 DRAFT (23.11 ~12:40 MSK): POLISH VARIANTS bench on the same students (hold-out S31 family 411..414).
# Why: s55 showed polish works through DIVERSITY (val, local check 23.11): pairwise corr of the 4 members O4 0.9802 → C4 0.9771 → P4 0.9704, single
#   NDCG flat (0.39871 / 0.39874 / 0.39863), family − single +0.00094 / +0.00125 / +0.00198. The teacher is the main source of member
#   correlation (round 10), so two cheap ways to decorrelate further:
#   arm K nn-731..734: polish WITHOUT the KD teacher (labels only), 2 epochs, lr 1e-4, from the final snapshot state (as s55's P4 nn-671..674)
#   arm Q nn-721..724: polish for 4 epochs instead of 2 (with KD), lr 1e-4
# Read (local n113): each arm vs P4 (nn-671..674, already in the plain + masked ruler caches) at the family / blend level, plain + masked ruler +
#   val; ADOPT a variant for the production re-polish if arm − P4 >= +0.0003 on the plain ruler with log-rank t >= 2, masked >= 0, val >= 0.
# Cost ≈ K wave 70 min + Q wave 140 min + rescoring / export 40 min ≈ 4.2 h × $1.196 ≈ $5. Chain: after S58 DONE; s57 then waits for S59 DONE.
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "S59 $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
fin() { echo "S59 DONE" >> runs/s19_markers.log; }
freem() { df -BM --output=avail /workspace | tail -1 | tr -dc 0-9; }
PY=.venv/bin/python
T=/workspace/agents/research_1119/maskruler; EXP=/workspace/agents/main/export_ruler_cache.py
log "armed (pid $$): polish variants (K = no teacher 731-734, Q = 4 epochs 721-724) on nn-411..414, waits for S58 DONE"
END=$(date -d "2026-11-23 20:00 UTC" +%s)
until grep -q "^S58 DONE" runs/s19_markers.log && ! pgrep -f "[s]cripts/(train|rescore)_nn.py|[s]core_rulermask" > /dev/null; do
  [ "$(date +%s)" -ge "$END" ] && { log "STOP: S58 never finished"; fin; exit 1; }; sleep 60; done
[ "$(md5sum < src/avito/nn.py | cut -c1-8)" = 3dca47ad ] && [ "$(md5sum < scripts/train_nn.py | cut -c1-8)" = 85b890df ] || { log "STOP: unexpected code md5"; fin; exit 1; }
for f in $T/score_rulermask.py $T/export_ruler_cache_masked.py $EXP; do [ -f $f ] || { log "STOP: $f missing"; fin; exit 1; }; done
for r in nn-721 nn-722 nn-723 nn-724 nn-731 nn-732 nn-733 nn-734; do [ -e runs/$r ] && { log "STOP: runs/$r exists"; fin; exit 1; }; done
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
  [ -n "$ho_runs" ] && { nice -n 19 env OMP_NUM_THREADS=2 $PY -I $EXP $ho_runs > runs/s59_export_$label.log 2>&1 \
    && { log "$label: plain export done ($ho_runs )"; for w in $ho_runs; do rm -rf runs/$w-ho; done; } \
    || log "$label: plain export FAILED ($(tail -1 runs/s59_export_$label.log | cut -c1-150))"; }
  two_at_a_time s_mask $done_runs
  for w in $done_runs; do [ -f runs/$w-hom/run.json ] && hom_runs="$hom_runs $w"; rm -f runs/$w/snap_states.pt; done
  [ -n "$hom_runs" ] && { nice -n 19 env OMP_NUM_THREADS=2 $PY -I $T/export_ruler_cache_masked.py $hom_runs > runs/s59_export_masked_$label.log 2>&1 \
    && { log "$label: masked export done ($hom_runs )"; for w in $hom_runs; do rm -rf runs/$w-hom; done; } \
    || log "$label: masked export FAILED ($(tail -1 runs/s59_export_masked_$label.log | cut -c1-150))"; }
  OK="$OK$done_runs"
  log "$label: rescored, exported, cleaned (free $(freem) MB)"; }
log "arm K (no teacher, 2 epochs): 731 (411) + 732 (412) on GPU0, 733 (413) + 734 (414) on GPU1"
ft 0 nn-731 nn-411 "--epochs 2" & sleep 60; ft 0 nn-732 nn-412 "--epochs 2" & sleep 60; ft 1 nn-733 nn-413 "--epochs 2" & sleep 60; ft 1 nn-734 nn-414 "--epochs 2" & wait
wave_read K nn-731 nn-732 nn-733 nn-734
log "arm Q (teacher16, 4 epochs): 721 (411) + 722 (412) on GPU0, 723 (413) + 724 (414) on GPU1"
ft 0 nn-721 nn-411 "--epochs 4 $KD16" & sleep 60; ft 0 nn-722 nn-412 "--epochs 4 $KD16" & sleep 60; ft 1 nn-723 nn-413 "--epochs 4 $KD16" & sleep 60; ft 1 nn-724 nn-414 "--epochs 4 $KD16" & wait
wave_read Q nn-721 nn-722 nn-723 nn-724
rm -rf runs/nn-411-last runs/nn-412-last runs/nn-413-last runs/nn-414-last
log "free $(freem) MB; ready for pull ($OK )"
t0=$(date +%s)
until [ -f runs/S59_PULLED ]; do [ $(( $(date +%s) - t0 )) -ge 3600 ] && { log "no S59_PULLED within 60 min -> go on"; break; }; sleep 30; done
fin
