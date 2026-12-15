#!/bin/bash
# s63 (23.11 ~17:15 MSK: s63 right after s61, s62 after s63): hivaze ideas as POLISH arms on 411..414
# (public MIT solution github.com/hivaze/avito-personal-ranking-2026; cross-check + patches by research_1123, runs/agents/research_1123/HIVAZE.md):
#   arm O nn-851..854: polish (2 epochs, teacher16) + listwise auxiliary loss toward the PRODUCTION DISPLAY ORDER of train feeds
#                      (--order-aux 0.5 --order-aux-to 0.1, weight per feed = 1 − P(randomized), fresh head, --fresh-lr-mult 10)
#                      = a cheap first gate for the from-scratch version (≈ $11) of the only idea here with NEW information
#   arm R nn-841..844: polish (4 epochs, teacher16) with a fresh zero-initialised history-RETRIEVAL block (--retrieve 16 --fresh-lr-mult 10);
#                      control = s59 arm Q nn-721..724 (4-epoch polish); one run per GPU (the block adds ≈ 2–2.5 GB)
# Code: runs/agents/research_1123/patches (CPU smoke ALL PASS) copied to /workspace/agents/main/hv: nn_hv.py 3fbc1b40, train_nn_hv.py da97e2f9,
#   hv_run.py 8ff9abce — hv_run.py injects nn_hv as avito.nn at run time (src/ and scripts/ stay untouched); rescoring goes through it too.
# Read as directions (research_1123 arms_read.py: "O vs P4", "R vs Q"); local reader n119. Cost ≈ O 70 + R 2×90 + rescoring 50 min ≈ 5 h ≈ $6.
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "S63 $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
fin() { echo "S63 DONE" >> runs/s19_markers.log; }
freem() { df -BM --output=avail /workspace | tail -1 | tr -dc 0-9; }
PY=.venv/bin/python
T=/workspace/agents/research_1119/maskruler; EXP=/workspace/agents/main/export_ruler_cache.py
log "armed (pid $$): hivaze polish arms (O display-order aux 851-854, R history retrieval 841-844) on nn-411..414, waits for ${S63_AFTER:-S61} DONE"
END=$(date -d "${S63_WAIT_UNTIL:-2026-11-24 06:00 UTC}" +%s)
until grep -q "^${S63_AFTER:-S61} DONE" runs/s19_markers.log && ! pgrep -f "[s]cripts/(train|rescore)_nn.py|[s]core_rulermask" > /dev/null; do
  [ "$(date +%s)" -ge "$END" ] && { log "STOP: ${S63_AFTER:-S61} never finished"; fin; exit 1; }; sleep 60; done
[ "$(md5sum < src/avito/nn.py | cut -c1-8)" = 3dca47ad ] && [ "$(md5sum < scripts/train_nn.py | cut -c1-8)" = 85b890df ] || { log "STOP: unexpected code md5"; fin; exit 1; }
for f in $T/score_rulermask.py $T/export_ruler_cache_masked.py $EXP; do [ -f $f ] || { log "STOP: $f missing"; fin; exit 1; }; done
HV=/workspace/agents/main/hv
[ "$(md5sum < $HV/nn_hv.py | cut -c1-8)" = 3fbc1b40 ] && [ "$(md5sum < $HV/train_nn_hv.py | cut -c1-8)" = da97e2f9 ] && [ "$(md5sum < $HV/hv_run.py | cut -c1-8)" = 8ff9abce ] \
  || { log "STOP: hv patch md5 wrong"; fin; exit 1; }
for r in nn-841 nn-842 nn-843 nn-844 nn-851 nn-852 nn-853 nn-854; do [ -e runs/$r ] && { log "STOP: runs/$r exists"; fin; exit 1; }; done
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
  CUDA_VISIBLE_DEVICES=$gpu $PY -I $HV/hv_run.py patched $HV/train_nn_hv.py $ALL $BASE $VN $HD $HO $COMMON $extra --polish --init runs/$base-last --seed "${SEED[$base]}" \
    --out "runs/$out" > "runs/$out.log" 2>&1; }
s_plain() { local gpu=$1 run=$2
  CUDA_VISIBLE_DEVICES=$gpu $PY -I $HV/hv_run.py patched scripts/rescore_nn.py --run runs/$run --snap-states 6 --skip-test --heldout-randp runs/randp $SPL --out runs/$run-ho > runs/$run-ho.log 2>&1; }
s_mask() { local gpu=$1 run=$2
  CUDA_VISIBLE_DEVICES=$gpu $PY -I $HV/hv_run.py patched $T/score_rulermask.py -- --run runs/$run --snap-states 6 --skip-test --heldout-randp runs/randp $SPL --out runs/$run-hom > runs/$run-hom.log 2>&1; }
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
  [ -n "$ho_runs" ] && { nice -n 19 env OMP_NUM_THREADS=2 $PY -I $EXP $ho_runs > runs/s63_export_$label.log 2>&1 \
    && { log "$label: plain export done ($ho_runs )"; for w in $ho_runs; do rm -rf runs/$w-ho; done; } \
    || log "$label: plain export FAILED ($(tail -1 runs/s63_export_$label.log | cut -c1-150))"; }
  two_at_a_time s_mask $done_runs
  for w in $done_runs; do [ -f runs/$w-hom/run.json ] && hom_runs="$hom_runs $w"; rm -f runs/$w/snap_states.pt; done
  [ -n "$hom_runs" ] && { nice -n 19 env OMP_NUM_THREADS=2 $PY -I $T/export_ruler_cache_masked.py $hom_runs > runs/s63_export_masked_$label.log 2>&1 \
    && { log "$label: masked export done ($hom_runs )"; for w in $hom_runs; do rm -rf runs/$w-hom; done; } \
    || log "$label: masked export FAILED ($(tail -1 runs/s63_export_masked_$label.log | cut -c1-150))"; }
  OK="$OK$done_runs"
  log "$label: rescored, exported, cleaned (free $(freem) MB)"; }
log "arm O (display-order aux, 2 epochs): 851 (411) + 852 (412) on GPU0, 853 (413) + 854 (414) on GPU1"
ft 0 nn-851 nn-411 "--epochs 2 $KD16 --order-aux 0.5 --order-aux-to 0.1 --fresh-lr-mult 10" & sleep 60; ft 0 nn-852 nn-412 "--epochs 2 $KD16 --order-aux 0.5 --order-aux-to 0.1 --fresh-lr-mult 10" & sleep 60; ft 1 nn-853 nn-413 "--epochs 2 $KD16 --order-aux 0.5 --order-aux-to 0.1 --fresh-lr-mult 10" & sleep 60; ft 1 nn-854 nn-414 "--epochs 2 $KD16 --order-aux 0.5 --order-aux-to 0.1 --fresh-lr-mult 10" & wait
wave_read O nn-851 nn-852 nn-853 nn-854
log "arm R wave 1 (retrieval block, 4 epochs, one run per GPU): 841 (411) on GPU0, 842 (412) on GPU1"
ft 0 nn-841 nn-411 "--epochs 4 $KD16 --retrieve 16 --fresh-lr-mult 10" & sleep 60; ft 1 nn-842 nn-412 "--epochs 4 $KD16 --retrieve 16 --fresh-lr-mult 10" & wait
wave_read R1 nn-841 nn-842
log "arm R wave 2: 843 (413) on GPU0, 844 (414) on GPU1"
ft 0 nn-843 nn-413 "--epochs 4 $KD16 --retrieve 16 --fresh-lr-mult 10" & sleep 60; ft 1 nn-844 nn-414 "--epochs 4 $KD16 --retrieve 16 --fresh-lr-mult 10" & wait
wave_read R2 nn-843 nn-844
rm -rf runs/nn-411-last runs/nn-412-last runs/nn-413-last runs/nn-414-last
log "free $(freem) MB; ready for pull ($OK )"
t0=$(date +%s)
until [ -f runs/S63_PULLED ]; do [ $(( $(date +%s) - t0 )) -ge 3600 ] && { log "no S63_PULLED within 60 min -> go on"; break; }; sleep 30; done
fin
