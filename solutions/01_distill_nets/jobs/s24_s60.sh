#!/bin/bash
# s60 DRAFT (23.11 ~12:45 MSK; NOT ARMED — needs the s59 / s57 outcomes): POLISH VARIANTS round 2 on 411..414.
# Why: s55 polish works through decorrelation (member spread ×1.29 in every segment); literature: fine-tunes from one checkpoint stay in one
#   basin, "semi-local" steps (higher lr, StarSSE, Sadrtdinov et al. NeurIPS 2023) and hyperparameter diversity (hyper-deep ensembles, Wenzel
#   et al. NeurIPS 2020) add diversity without leaving the basin. Two more polish types (with teacher16 KD, from the final snapshot state):
#   arm L nn-741..744: polish at lr 3e-4 (3x), 2 epochs                       (semi-local)
#   arm T nn-771..774: TEST-FAITHFUL polish: --i2v-age-mask 0.009,0.025,0.50,0.88 (candidate vectors hidden by listing age as on test) +
#                      --i2v-hist-mask 0.657,0.688,0.757,0.842,0.918,1.0 (history vectors by position: on test ~45 % of the newest events lack
#                      vectors vs ~20 % in train); TRAIN-chunk data options (not architecture) -> work with --init; judge on the MASKED ruler.
#                      Never tested alone: the age mask only inside rejected bundles (s47d with 16 ep + depth, s52 with the cold adapter), the
#                      history mask only in s25 (nn-263/264, single pairs +0.0006 / −0.0003).
#   arm W nn-791..794: polish + the EVEN val half mixed in ONCE per epoch (--mix-val-even 1: labels only, no KD; small weight on purpose —
#                      11-07 ×8 overfit: −0.0004 on the held-out half); user idea 23.11. Judge on the ODD val half + both rulers.
# Read (local n116, to write): each arm vs P4 (nn-671..674) on plain + masked ruler + val (adopt at >= +0.0003, t >= 2, masked >= 0, val >= 0),
#   plus heterogeneous families from {P, K, Q, L, T} (n115 logic); T is judged first on the masked ruler. Cost ≈ L 60 + T 60 + W 60 min + rescoring 60 min ≈ 4 h ≈ $4.8.
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "S60 $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
fin() { echo "S60 DONE" >> runs/s19_markers.log; }
freem() { df -BM --output=avail /workspace | tail -1 | tr -dc 0-9; }
PY=.venv/bin/python
T=/workspace/agents/research_1119/maskruler; EXP=/workspace/agents/main/export_ruler_cache.py
log "armed (pid $$): polish variants round 2 (L = lr 3e-4 741-744, T = test-faithful vector masks 771-774, W = val-even ×1 791-794) on nn-411..414, waits for ${S60_AFTER:-S57} DONE"
END=$(date -d "${S60_WAIT_UNTIL:-2026-11-24 14:00 UTC}" +%s)
until grep -q "^${S60_AFTER:-S57} DONE" runs/s19_markers.log && ! pgrep -f "[s]cripts/(train|rescore)_nn.py|[s]core_rulermask" > /dev/null; do
  [ "$(date +%s)" -ge "$END" ] && { log "STOP: ${S60_AFTER:-S57} never finished"; fin; exit 1; }; sleep 60; done
[ "$(md5sum < src/avito/nn.py | cut -c1-8)" = 3dca47ad ] && [ "$(md5sum < scripts/train_nn.py | cut -c1-8)" = 85b890df ] || { log "STOP: unexpected code md5"; fin; exit 1; }
for f in $T/score_rulermask.py $T/export_ruler_cache_masked.py $EXP; do [ -f $f ] || { log "STOP: $f missing"; fin; exit 1; }; done
for r in nn-741 nn-742 nn-743 nn-744 nn-771 nn-772 nn-773 nn-774 nn-791 nn-792 nn-793 nn-794; do [ -e runs/$r ] && { log "STOP: runs/$r exists"; fin; exit 1; }; done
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
BASE="--amp fp16 --ema 0.999 --eval-every 8000 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states"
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
  [ -n "$ho_runs" ] && { nice -n 19 env OMP_NUM_THREADS=2 $PY -I $EXP $ho_runs > runs/s60_export_$label.log 2>&1 \
    && { log "$label: plain export done ($ho_runs )"; for w in $ho_runs; do rm -rf runs/$w-ho; done; } \
    || log "$label: plain export FAILED ($(tail -1 runs/s60_export_$label.log | cut -c1-150))"; }
  two_at_a_time s_mask $done_runs
  for w in $done_runs; do [ -f runs/$w-hom/run.json ] && hom_runs="$hom_runs $w"; rm -f runs/$w/snap_states.pt; done
  [ -n "$hom_runs" ] && { nice -n 19 env OMP_NUM_THREADS=2 $PY -I $T/export_ruler_cache_masked.py $hom_runs > runs/s60_export_masked_$label.log 2>&1 \
    && { log "$label: masked export done ($hom_runs )"; for w in $hom_runs; do rm -rf runs/$w-hom; done; } \
    || log "$label: masked export FAILED ($(tail -1 runs/s60_export_masked_$label.log | cut -c1-150))"; }
  OK="$OK$done_runs"
  log "$label: rescored, exported, cleaned (free $(freem) MB)"; }
log "arm L (teacher16, lr 3e-4, 2 epochs): 741 (411) + 742 (412) on GPU0, 743 (413) + 744 (414) on GPU1"
ft 0 nn-741 nn-411 "--epochs 2 --lr 3e-4 $KD16" & sleep 60; ft 0 nn-742 nn-412 "--epochs 2 --lr 3e-4 $KD16" & sleep 60; ft 1 nn-743 nn-413 "--epochs 2 --lr 3e-4 $KD16" & sleep 60; ft 1 nn-744 nn-414 "--epochs 2 --lr 3e-4 $KD16" & wait
wave_read L nn-741 nn-742 nn-743 nn-744
TM="--i2v-age-mask 0.009,0.025,0.50,0.88 --i2v-hist-mask 0.657,0.688,0.757,0.842,0.918,1.0"
log "arm T (teacher16, test-faithful vector masks, 2 epochs): 771 (411) + 772 (412) on GPU0, 773 (413) + 774 (414) on GPU1"
ft 0 nn-771 nn-411 "--epochs 2 --lr 1e-4 $TM $KD16" & sleep 60; ft 0 nn-772 nn-412 "--epochs 2 --lr 1e-4 $TM $KD16" & sleep 60; ft 1 nn-773 nn-413 "--epochs 2 --lr 1e-4 $TM $KD16" & sleep 60; ft 1 nn-774 nn-414 "--epochs 2 --lr 1e-4 $TM $KD16" & wait
wave_read T nn-771 nn-772 nn-773 nn-774
log "arm W (teacher16, polish + val-even x1, 2 epochs): 791 (411) + 792 (412) on GPU0, 793 (413) + 794 (414) on GPU1"
ft 0 nn-791 nn-411 "--epochs 2 --lr 1e-4 --mix-val-even 1 $KD16" & sleep 60; ft 0 nn-792 nn-412 "--epochs 2 --lr 1e-4 --mix-val-even 1 $KD16" & sleep 60; ft 1 nn-793 nn-413 "--epochs 2 --lr 1e-4 --mix-val-even 1 $KD16" & sleep 60; ft 1 nn-794 nn-414 "--epochs 2 --lr 1e-4 --mix-val-even 1 $KD16" & wait
wave_read W nn-791 nn-792 nn-793 nn-794
rm -rf runs/nn-411-last runs/nn-412-last runs/nn-413-last runs/nn-414-last
log "free $(freem) MB; ready for pull ($OK )"
t0=$(date +%s)
until [ -f runs/S60_PULLED ]; do [ $(( $(date +%s) - t0 )) -ge 3600 ] && { log "no S60_PULLED within 60 min -> go on"; break; }; sleep 30; done
fin
