#!/bin/bash
# s55 v2 (22.11 ~21:10 UTC; replaces the armed v1 = jobs/s55_polish_bench_draft.sh, md5 4d0cf920, before any GPU work).
# DISK RE-CUT. v1 kept all 8 snapshot-state files (249 MB each) and all 16 -ho / -hom dirs (~80 MB each) until the end: peak ≈ 3.8 GB,
#   while s52 v2b (started 20:53 UTC) keeps its own snapshot states and -ho dirs (≈ 1.3 GB) -> ≈ 1.1 GB free after s52 -> v1 would STOP.
# v2: (1) at start, remove s52's dead weight (snapshot states + -ho dirs of runs whose plain ruler export exists: 8 files in the cache);
#     (2) rescore / export / clean PER WAVE: plain rescore -> export -> rm -ho; masked rescore -> rm snapshot states -> export -> rm -hom;
#         each wave runs 4 at once (2 per GPU) with >= 2200 / 2000 MB free, else one pair at a time (>= 1300 / 1100 MB), else skipped.
# Unchanged from v1: idea, run names, recipes, seeds, init from snap_states.pt[-1], code md5 checks, markers incl. the final
#   "free ... MB; ready for pull (...)" line that jobs/local/n109_s55_read_draft.sh waits for, the 90-min wait for S55_PULLED.
# Idea (unfinished since 11-13): Layer 6 (RecSys Challenge 2023 winners) end training with a short supervised fine-tune at lower dropout
#   ("Dropout Reduces Underfitting", ICML 2023). Gen-15 pair from nn-183: control continuation (2 ep, lr 1e-4) snap 0.39607 vs --polish
#   (dropout 0, no history masking) 0.39634 = +0.00027 (same best-val start). Here: the hold-out S31 family nn-411..414, two 2-epoch
#   continuations from the FINAL snapshot state, lr 1e-4 -> 1e-5, own recipe and seed: control nn-661..664 | polish nn-671..674.
# Read (local n109): POLISH SUPPORTED if ruler (plain) polish4 − control4 >= +0.0002 with log-rank t >= 2 AND val >= 0 AND masked >= 0.
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "S55 $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
fin() { echo "S55 DONE" >> runs/s19_markers.log; }
freem() { df -BM --output=avail /workspace | tail -1 | tr -dc 0-9; }
PY=.venv/bin/python
T=/workspace/agents/research_1119/maskruler; EXP=/workspace/agents/main/export_ruler_cache.py
CACHE=/workspace/agents/main/ruler_cache/runs
log "armed (pid $$): polish bench v2 (disk re-cut: per-wave rescoring + clean-up) on nn-411..414 (control 661-664 vs polish 671-674), ruler read"
END=$(date -d "${S55_WAIT_UNTIL:-2026-11-23 14:00 UTC}" +%s)
until { [ -z "${S55_AFTER:-S52}" ] || grep -q "^${S55_AFTER:-S52} DONE" runs/s19_markers.log; } && ! pgrep -f "[s]cripts/(train|rescore)_nn.py" > /dev/null; do
  [ "$(date +%s)" -ge "$END" ] && { log "STOP: ${S55_AFTER:-S52} never finished"; fin; exit 1; }; sleep 60; done
[ "$(md5sum < src/avito/nn.py | cut -c1-8)" = 3dca47ad ] && [ "$(md5sum < scripts/train_nn.py | cut -c1-8)" = 85b890df ] \
  || { log "STOP: unexpected code md5 (s52 must have restored the original code)"; fin; exit 1; }
for f in $T/score_rulermask.py $T/export_ruler_cache_masked.py $EXP; do [ -f $f ] || { log "STOP: $f missing"; fin; exit 1; }; done
for r in nn-661 nn-662 nn-663 nn-664 nn-671 nn-672 nn-673 nn-674; do [ -e runs/$r ] && { log "STOP: runs/$r exists"; fin; exit 1; }; done
# ---- (1) s52 leftovers: only for runs whose plain ruler member is exported (8 chunk files)
gone=""; for r in nn-531 nn-532 nn-533 nn-534; do
  [ "$(ls $CACHE/$r-ho/*_ho_scores.npy 2>/dev/null | wc -l)" = 8 ] || continue
  rm -f runs/$r/snap_states.pt; rm -rf runs/$r-ho; gone="$gone $r"
done
log "s52 leftovers removed for:${gone:- none} (free $(freem) MB)"
free=$(freem); [ "${free:-0}" -ge 1500 ] || { log "STOP: only ${free} MB free (need 1500 for one pair at a time)"; fin; exit 1; }
# ---- init dirs from the FINAL snapshot state of each member
for b in nn-411 nn-412 nn-413 nn-414; do
  [ -f runs/$b/snap_states.pt ] || { log "STOP: runs/$b/snap_states.pt missing"; fin; exit 1; }
  mkdir -p runs/$b-last && cp runs/$b/run.json runs/$b-last/run.json
  $PY -I -c "import torch; s = torch.load('runs/$b/snap_states.pt', map_location='cpu', weights_only=True); torch.save(s[-1], 'runs/$b-last/model.pt'); print(len(s))" \
    > runs/$b-last/extract.log 2>&1 || { log "STOP: could not extract the last state of $b"; fin; exit 1; }
done
log "init dirs ready (last snapshot state of nn-411..414)"
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
SPL=$(for d in data/compact/train_*_*; do printf -- "--score-split %s " "$d"; done)
KD="--amp fp16 --ema 0.999 --distill runs/teacher16 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 2 --lr 1e-4 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states"
COMMON="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --mask-aux 1.0 --hist-mask 0.15"
VN="--i2v-dir runs/multi_clean_tables --i2v-cos 64:192 --xfeat-dir /workspace/avito/xfeat_f5n --xfeat-host --stop-aux 0.3"
HD="--f5-head 64 --f5-head-in static"
HO="--holdout-randp runs/randp --holdout-thr 0.5"
declare -A SEED=([nn-411]=3101 [nn-412]=3102 [nn-413]=3103 [nn-414]=3104)
ft() { local gpu=$1 out=$2 base=$3 extra=$4
  CUDA_VISIBLE_DEVICES=$gpu $PY -I scripts/train_nn.py $ALL $KD $VN $HD $HO $COMMON $extra --init runs/$base-last --seed "${SEED[$base]}" \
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
      log "$w: $($PY -I -c "import json; j = json.load(open('runs/$w/run.json')); print('snap_val', round(j.get('snap_val', 0), 5), 'polish', j.get('polish'), 'init', j.get('init'))" 2>/dev/null)"
    else log "WARN: $w did not finish ($(tail -1 runs/$w.log | cut -c1-120))"; fi
  done
  [ -n "$done_runs" ] || return 0
  two_at_a_time s_plain $done_runs
  for w in $done_runs; do [ -f runs/$w-ho/run.json ] && ho_runs="$ho_runs $w"; done
  [ -n "$ho_runs" ] && { nice -n 19 env OMP_NUM_THREADS=2 $PY -I $EXP $ho_runs > runs/s55_export_$label.log 2>&1 \
    && { log "$label: plain export done ($ho_runs )"; for w in $ho_runs; do rm -rf runs/$w-ho; done; } \
    || log "$label: plain export FAILED ($(tail -1 runs/s55_export_$label.log | cut -c1-150))"; }
  two_at_a_time s_mask $done_runs
  for w in $done_runs; do [ -f runs/$w-hom/run.json ] && hom_runs="$hom_runs $w"; rm -f runs/$w/snap_states.pt; done
  [ -n "$hom_runs" ] && { nice -n 19 env OMP_NUM_THREADS=2 $PY -I $T/export_ruler_cache_masked.py $hom_runs > runs/s55_export_masked_$label.log 2>&1 \
    && { log "$label: masked export done ($hom_runs )"; for w in $hom_runs; do rm -rf runs/$w-hom; done; } \
    || log "$label: masked export FAILED ($(tail -1 runs/s55_export_masked_$label.log | cut -c1-150))"; }
  OK="$OK$done_runs"
  log "$label: rescored, exported, cleaned (free $(freem) MB)"; }
run4() { local label=$1 b1=$2 b2=$3 c1=$4 p1=$5 c2=$6 p2=$7   # 4 at once, 2 per GPU (v1 layout)
  log "$label: control $c1 ($b1) + polish $p1 ($b1) on GPU0, control $c2 ($b2) + polish $p2 ($b2) on GPU1 (free $(freem) MB)"
  ft 0 $c1 $b1 "" & sleep 60; ft 0 $p1 $b1 "--polish" & sleep 60; ft 1 $c2 $b2 "" & sleep 60; ft 1 $p2 $b2 "--polish" & wait
  wave_read $label $c1 $p1 $c2 $p2; }
run2() { local label=$1 b=$2 c=$3 p=$4   # one pair: control on GPU0, polish on GPU1
  log "$label: control $c ($b) on GPU0 + polish $p ($b) on GPU1 (free $(freem) MB)"
  ft 0 $c $b "" & sleep 60; ft 1 $p $b "--polish" & wait
  wave_read $label $c $p; }
stage() { local free; free=$(freem)   # label b1 b2 c1 p1 c2 p2 need4 need2 (MB)
  if [ "${free:-0}" -ge $8 ]; then run4 "$1" $2 $3 $4 $5 $6 $7
  elif [ "${free:-0}" -ge $9 ]; then log "$1: only ${free} MB free -> one pair at a time"; run2 "${1}a" $2 $4 $5; run2 "${1}b" $3 $6 $7
  else log "WARN: $1 skipped (only ${free} MB free)"; fi; }
# needs: 4 at once ≈ 4 x 321 MB (run dirs with snapshot states) + 4 x 81 MB (-ho) + 100 MB export ≈ 1.7 GB (+ margin); a pair ≈ 0.85 GB
stage w1 nn-411 nn-412 nn-661 nn-671 nn-662 nn-672 2200 1300
rm -rf runs/nn-411-last runs/nn-412-last
stage w2 nn-413 nn-414 nn-663 nn-673 nn-664 nn-674 2000 1100
rm -rf runs/nn-413-last runs/nn-414-last
log "free $(freem) MB; ready for pull ($OK )"
t0=$(date +%s)
until [ -f runs/S55_PULLED ]; do [ $(( $(date +%s) - t0 )) -ge 5400 ] && { log "no S55_PULLED within 90 min -> release the box"; break; }; sleep 30; done
fin
