#!/bin/bash
# s61 DRAFT (23.11 ~13:15 MSK; NOT ARMED — only if s57 CONFIRMS causal SSL): CS-POLISH bench on 411..414.
# Why: causal SSL (next-event InfoNCE instead of masked-item InfoNCE) = +0.0012 on one from-scratch pair (s52 nn-534), masked +0.0006 (s56);
#   rolling it out from scratch = 12 epochs × every family (3 nights). Cheaper route to test: give the EXISTING students the causal objective in
#   their polish: from the final snapshot state, 2 epochs, lr 1e-4, --polish --hist-mask 0 --ssl-causal 1 (a fresh causal_head; code
#   runs/agents/main/search_1121/train_nn_search_cspolish.py md5 0357a6cd = the s52 search patch cb88186f + non-strict --init for that head;
#   nn_search.py 366c2593; CPU smoke smoke_cspolish.py ALL PASS).
#   arm C nn-781..784 (twins of 411..414, own seeds) vs P4 = s55's plain polish nn-671..674.
# Read (local, n116-style): ADOPT CS-polish for production if C4 − P4 >= +0.0003 on the plain ruler with log-rank t >= 2 and masked >= 0 and val >= 0.
# Cost ≈ 70 min + rescoring 25 min ≈ 1.6 h ≈ $2. Chain: after ${S61_AFTER:-S60} DONE.
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "S61 $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
fin() { echo "S61 DONE" >> runs/s19_markers.log; }
freem() { df -BM --output=avail /workspace | tail -1 | tr -dc 0-9; }
PY=.venv/bin/python
T=/workspace/agents/research_1119/maskruler; EXP=/workspace/agents/main/export_ruler_cache.py
log "armed (pid $$): CS-polish (781-784) on nn-411..414, waits for ${S61_AFTER:-S60} DONE"
END=$(date -d "${S61_WAIT_UNTIL:-2026-11-24 18:00 UTC}" +%s)
until grep -q "^${S61_AFTER:-S60} DONE" runs/s19_markers.log && ! pgrep -f "[s]cripts/(train|rescore)_nn.py|[s]core_rulermask" > /dev/null; do
  [ "$(date +%s)" -ge "$END" ] && { log "STOP: ${S61_AFTER:-S60} never finished"; fin; exit 1; }; sleep 60; done
[ "$(md5sum < src/avito/nn.py | cut -c1-8)" = 3dca47ad ] && [ "$(md5sum < scripts/train_nn.py | cut -c1-8)" = 85b890df ] || { log "STOP: unexpected code md5"; fin; exit 1; }
P=/workspace/agents/main/search_1121; NN_NEW=366c2593; TR_CSP=0357a6cd
[ "$(md5sum < $P/nn_search.py | cut -c1-8)" = $NN_NEW ] && [ "$(md5sum < $P/train_nn_search_cspolish.py | cut -c1-8)" = $TR_CSP ] \
  && [ "$(md5sum < $P/orig_nn_3dca47ad.py | cut -c1-8)" = 3dca47ad ] && [ "$(md5sum < $P/orig_train_nn_85b890df.py | cut -c1-8)" = 85b890df ] \
  || { log "STOP: patch / backup md5 wrong"; fin; exit 1; }
restore() { cp $P/orig_nn_3dca47ad.py src/avito/nn.py && cp $P/orig_train_nn_85b890df.py scripts/train_nn.py \
  && log "original code restored (nn $(md5sum < src/avito/nn.py | cut -c1-8), train_nn $(md5sum < scripts/train_nn.py | cut -c1-8))"; }
cp $P/nn_search.py src/avito/nn.py && cp $P/train_nn_search_cspolish.py scripts/train_nn.py && trap restore EXIT
log "CS-polish patch deployed: nn $(md5sum < src/avito/nn.py | cut -c1-8), train_nn $(md5sum < scripts/train_nn.py | cut -c1-8)"
for f in $T/score_rulermask.py $T/export_ruler_cache_masked.py $EXP; do [ -f $f ] || { log "STOP: $f missing"; fin; exit 1; }; done
for r in nn-781 nn-782 nn-783 nn-784; do [ -e runs/$r ] && { log "STOP: runs/$r exists"; fin; exit 1; }; done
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
  [ -n "$ho_runs" ] && { nice -n 19 env OMP_NUM_THREADS=2 $PY -I $EXP $ho_runs > runs/s61_export_$label.log 2>&1 \
    && { log "$label: plain export done ($ho_runs )"; for w in $ho_runs; do rm -rf runs/$w-ho; done; } \
    || log "$label: plain export FAILED ($(tail -1 runs/s61_export_$label.log | cut -c1-150))"; }
  two_at_a_time s_mask $done_runs
  for w in $done_runs; do [ -f runs/$w-hom/run.json ] && hom_runs="$hom_runs $w"; rm -f runs/$w/snap_states.pt; done
  [ -n "$hom_runs" ] && { nice -n 19 env OMP_NUM_THREADS=2 $PY -I $T/export_ruler_cache_masked.py $hom_runs > runs/s61_export_masked_$label.log 2>&1 \
    && { log "$label: masked export done ($hom_runs )"; for w in $hom_runs; do rm -rf runs/$w-hom; done; } \
    || log "$label: masked export FAILED ($(tail -1 runs/s61_export_masked_$label.log | cut -c1-150))"; }
  OK="$OK$done_runs"
  log "$label: rescored, exported, cleaned (free $(freem) MB)"; }
log "arm C (CS-polish: teacher16, --hist-mask 0 --ssl-causal 1, 2 epochs): 781 (411) + 782 (412) on GPU0, 783 (413) + 784 (414) on GPU1"
CS="--hist-mask 0 --ssl-causal 1"
ft 0 nn-781 nn-411 "--epochs 2 --lr 1e-4 $CS $KD16" & sleep 60; ft 0 nn-782 nn-412 "--epochs 2 --lr 1e-4 $CS $KD16" & sleep 60; ft 1 nn-783 nn-413 "--epochs 2 --lr 1e-4 $CS $KD16" & sleep 60; ft 1 nn-784 nn-414 "--epochs 2 --lr 1e-4 $CS $KD16" & wait
wave_read C nn-781 nn-782 nn-783 nn-784
restore && trap - EXIT
rm -rf runs/nn-411-last runs/nn-412-last runs/nn-413-last runs/nn-414-last
log "free $(freem) MB; ready for pull ($OK )"
t0=$(date +%s)
until [ -f runs/S61_PULLED ]; do [ $(( $(date +%s) - t0 )) -ge 3600 ] && { log "no S61_PULLED within 60 min -> go on"; break; }; sleep 30; done
fin
