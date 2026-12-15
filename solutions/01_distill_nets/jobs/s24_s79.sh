#!/bin/bash
# s79 = s75 re-armed 26.11 under a fresh marker (s75 stopped on 25.11 for disk: 1729 MB free; box: jobs/s24_s79.sh): randomized-feed polish done properly. s74 (arm D, 2 epochs = 1,042
# steps, EMA 0.999) was still rising at its end and its EMA (≈ 1,000-step horizon) kept about half of the start weights; vs the unpolished
# base it gained +0.0004 on the ruler, P4 (all feeds) +0.0011. Two arms, EMA 0.99, eval every 300 steps:
#   D8 nn-1351..1354  8 epochs only on randomized train feeds (≈ 4,200 steps) from the last state of the bench 411..414, seeds 3101-3104
#   PD nn-1361..1364  4 epochs only on randomized train feeds from the POLISHED P4 671..674 (model.pt), seeds 3101-3104
# Read vs P4 671..674: family_read.py "D8-P=1351-1354:671-674" "PD-P=1361-1364:671-674" (val single state + lagged, plain ruler).
# Runs after s73's GPU work (its pull point); never next to other GPU jobs.
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "S79 $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
fin() { echo "S79 DONE" >> runs/s19_markers.log; }
freem() { df -BM --output=avail /workspace | tail -1 | tr -dc 0-9; }
PY=.venv/bin/python; EXP=/workspace/agents/main/export_ruler_cache.py
END=$(( $(date +%s) + 20 * 3600 ))
log "armed (pid $$): D8 nn-1351..1354 + PD nn-1361..1364 (randomized-feed polish, EMA 0.99); after s80's GPU work"
MARK0=$(wc -l < runs/s19_markers.log)  # 26.11: runs after s80 (PLE polish gate): its pull point / DONE written AFTER this launch
until tail -n +$((MARK0 + 1)) runs/s19_markers.log | grep -Eq "^S80 [0-9]{2}:[0-9]{2} free .*ready for pull \(|^S80 DONE"; do
  [ "$(date +%s)" -ge "$END" ] && { log "STOP: s80 never finished"; fin; exit 1; }; sleep 60; done
until ! pgrep -f "[s]cripts/(train|rescore)_nn.py|[t]rain_nn_hv.py|[t]rain_nn_valft.py|[t]rain_nn_nx.py|[t]rain_nn_redraw.py|[s]core_rulermask|[h]v_run.py|[n]x_run.py|[a-z]*_run.py|[t]rain_nn_[a-z]*.py" > /dev/null; do sleep 30; done
log "GPUs free"
[ "$(md5sum < src/avito/nn.py | cut -c1-8)" = 3dca47ad ] && [ "$(md5sum < scripts/train_nn.py | cut -c1-8)" = 85b890df ] || { log "STOP: unexpected code md5"; fin; exit 1; }
for i in 1351 1352 1353 1354 1361 1362 1363 1364; do [ -e runs/nn-$i ] && { log "STOP: runs/nn-$i exists"; fin; exit 1; }; done
free=$(freem); [ "${free:-0}" -ge 2000 ] || { log "STOP: only ${free} MB free"; fin; exit 1; }
for b in nn-411 nn-412 nn-413 nn-414; do
  [ -f runs/$b/snap_states.pt ] || { log "STOP: runs/$b/snap_states.pt missing"; fin; exit 1; }
  mkdir -p runs/$b-last && cp runs/$b/run.json runs/$b-last/run.json
  $PY -I -c "import torch; s = torch.load('runs/$b/snap_states.pt', map_location='cpu', weights_only=True); torch.save(s[-1], 'runs/$b-last/model.pt')" \
    > runs/$b-last/extract.log 2>&1 || { log "STOP: could not extract the last state of $b"; fin; exit 1; }
done
for b in nn-671 nn-672 nn-673 nn-674; do [ -f runs/$b/model.pt ] || { log "STOP: runs/$b/model.pt missing"; fin; exit 1; }; done
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
SPL=$(for d in data/compact/train_*_*; do printf -- "--score-split %s " "$d"; done)
BASE="--amp fp16 --ema 0.99 --eval-every 300 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states --lr 1e-4"
KD16="--distill runs/teacher16 --distill-form softmax --distill-weight 2.0"
COMMON="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --mask-aux 1.0 --hist-mask 0.15"
VN="--i2v-dir runs/multi_clean_tables --i2v-cos 64:192 --xfeat-dir /workspace/avito/xfeat_f5n --xfeat-host --stop-aux 0.3"
HD="--f5-head 64 --f5-head-in static"
HO="--holdout-randp runs/randp --holdout-thr 0.5"
RF="--feed-p-dir runs/randp --feed-p-min 0.5"
# ft GPU OUT INIT_DIR SEED EPOCHS
ft() { CUDA_VISIBLE_DEVICES=$1 $PY -I scripts/train_nn.py $ALL $BASE --epochs $5 $VN $HD $HO $COMMON $KD16 $RF --polish --init $3 --seed $4 \
    --out "runs/$2" > "runs/$2.log" 2>&1; }
s_plain() { CUDA_VISIBLE_DEVICES=$1 $PY -I scripts/rescore_nn.py --run runs/$2 --snap-states 6 --skip-test --heldout-randp runs/randp $SPL --out runs/$2-ho > runs/$2-ho.log 2>&1; }
s_lag() { [ -f runs/lagval/HYBRID_OK ] || return 0; CUDA_VISIBLE_DEVICES=$1 $PY -I scripts/rescore_nn.py --run runs/$2 --skip-test --i2v-dir runs/lagval/tables --out runs/$2-vlag > runs/$2-vlag.log 2>&1; }
two() { local fn=$1; shift; while [ $# -gt 0 ]; do $fn 0 $1 & [ $# -gt 1 ] && $fn 1 $2 & wait; shift; [ $# -gt 0 ] && shift; done; }
OK=""
# wave LABEL EPOCHS INIT1..4 OUT1..4
wave() { local label=$1 ep=$2; shift 2; local inits=($1 $2 $3 $4) outs=($5 $6 $7 $8) seeds=(3101 3102 3103 3104) w done_runs="" ho=""
  log "wave $label: ${outs[*]} from ${inits[*]}, $ep epochs"
  ft 0 ${outs[0]} ${inits[0]} ${seeds[0]} $ep & sleep 60; ft 0 ${outs[1]} ${inits[1]} ${seeds[1]} $ep & sleep 60
  ft 1 ${outs[2]} ${inits[2]} ${seeds[2]} $ep & sleep 60; ft 1 ${outs[3]} ${inits[3]} ${seeds[3]} $ep & wait
  for w in "${outs[@]}"; do
    if [ -f runs/$w/val_scores_snap.npy ] && [ -f runs/$w/test_scores_snap.npy ]; then done_runs="$done_runs $w"
      log "$w: $($PY -I -c "import json; j = json.load(open('runs/$w/run.json')); print('snap_val', round(j.get('snap_val', 0), 5), 'ema', j.get('ema'), 'epochs', j.get('epochs'), 'init', j.get('init'))" 2>/dev/null); $(grep -m1 ' steps$' runs/$w.log)"
    else log "WARN: $w did not finish ($(tail -1 runs/$w.log | cut -c1-120))"; fi; done
  [ -n "$done_runs" ] || return 0
  two s_plain $done_runs; for w in $done_runs; do [ -f runs/$w-ho/run.json ] && ho="$ho $w"; done
  [ -n "$ho" ] && { nice -n 19 env OMP_NUM_THREADS=2 $PY -I $EXP $ho > runs/s79_export_$label.log 2>&1 && { for w in $ho; do rm -rf runs/$w-ho; done; } || log "$label: plain export FAILED"; }
  for w in $done_runs; do rm -f runs/$w/snap_states.pt; done
  two s_lag $done_runs
  OK="$OK$done_runs"; log "$label: done (plain:$ho), free $(freem) MB"; }
wave D8 8 runs/nn-411-last runs/nn-412-last runs/nn-413-last runs/nn-414-last nn-1351 nn-1352 nn-1353 nn-1354
wave PD 4 runs/nn-671 runs/nn-672 runs/nn-673 runs/nn-674 nn-1361 nn-1362 nn-1363 nn-1364
rm -rf runs/nn-411-last runs/nn-412-last runs/nn-413-last runs/nn-414-last
log "free $(freem) MB; ready for pull ($OK )"
t0=$(date +%s)
until [ -f runs/S79_PULLED ]; do [ $(( $(date +%s) - t0 )) -ge 3600 ] && { log "no S79_PULLED within 60 min"; break; }; sleep 30; done
fin
