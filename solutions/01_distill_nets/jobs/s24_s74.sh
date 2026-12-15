#!/bin/bash
# s74 (25.11 ~17:10 MSK; box: jobs/s24_s74.sh):
# arm D — 2-epoch polish of the bench 411..414 (last snapshot state; teacher16 KD 2, lr 1e-4, seeds 3101-3104) ONLY on the randomized train
# feeds (--feed-p-dir runs/randp --feed-p-min 0.5 with the ruler hold-out: the even-id half is the ruler, so the odd-id half ≈ 66K feeds,
# ≈ 1,030 steps), eval every 150 steps. Control = P4 nn-671..674 (same start, seeds and recipe, polished on ALL train feeds).
# Read on VAL (snapshot + single state), lagged val (hybrid) and the plain ruler (the held-out half of the SAME randomized population).
# Runs right after s72's GPU work and BEFORE s73 (s73 waits for this job's pull point).
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "S74 $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
fin() { echo "S74 DONE" >> runs/s19_markers.log; }
freem() { df -BM --output=avail /workspace | tail -1 | tr -dc 0-9; }
PY=.venv/bin/python; EXP=/workspace/agents/main/export_ruler_cache.py
END=$(( $(date +%s) + 30 * 3600 ))
log "armed (pid $$): arm D nn-1341..1344 (polish on randomized train feeds only); after s72's GPU work, before s73"
until grep -Eq "^S72 [0-9]{2}:[0-9]{2} free .*ready for pull \(|^S72 DONE" runs/s19_markers.log; do
  [ "$(date +%s)" -ge "$END" ] && { log "STOP: s72 never finished"; fin; exit 1; }; sleep 60; done
until ! pgrep -f "[s]cripts/(train|rescore)_nn.py|[t]rain_nn_hv.py|[t]rain_nn_valft.py|[t]rain_nn_nx.py|[t]rain_nn_redraw.py|[s]core_rulermask|[h]v_run.py|[n]x_run.py" > /dev/null; do sleep 30; done
log "GPUs free"
[ "$(md5sum < src/avito/nn.py | cut -c1-8)" = 3dca47ad ] && [ "$(md5sum < scripts/train_nn.py | cut -c1-8)" = 85b890df ] || { log "STOP: unexpected code md5"; fin; exit 1; }
for r in nn-1341 nn-1342 nn-1343 nn-1344; do [ -e runs/$r ] && { log "STOP: runs/$r exists"; fin; exit 1; }; done
free=$(freem); [ "${free:-0}" -ge 2000 ] || { log "STOP: only ${free} MB free"; fin; exit 1; }
for b in nn-411 nn-412 nn-413 nn-414; do
  [ -f runs/$b/snap_states.pt ] || { log "STOP: runs/$b/snap_states.pt missing"; fin; exit 1; }
  mkdir -p runs/$b-last && cp runs/$b/run.json runs/$b-last/run.json
  $PY -I -c "import torch; s = torch.load('runs/$b/snap_states.pt', map_location='cpu', weights_only=True); torch.save(s[-1], 'runs/$b-last/model.pt')" \
    > runs/$b-last/extract.log 2>&1 || { log "STOP: could not extract the last state of $b"; fin; exit 1; }
done
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
SPL=$(for d in data/compact/train_*_*; do printf -- "--score-split %s " "$d"; done)
BASE="--amp fp16 --ema 0.999 --eval-every 150 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states --epochs 2 --lr 1e-4"
KD16="--distill runs/teacher16 --distill-form softmax --distill-weight 2.0"
COMMON="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --mask-aux 1.0 --hist-mask 0.15"
VN="--i2v-dir runs/multi_clean_tables --i2v-cos 64:192 --xfeat-dir /workspace/avito/xfeat_f5n --xfeat-host --stop-aux 0.3"
HD="--f5-head 64 --f5-head-in static"
HO="--holdout-randp runs/randp --holdout-thr 0.5"
RF="--feed-p-dir runs/randp --feed-p-min 0.5"
declare -A SEED=([nn-411]=3101 [nn-412]=3102 [nn-413]=3103 [nn-414]=3104)
ft() { CUDA_VISIBLE_DEVICES=$1 $PY -I scripts/train_nn.py $ALL $BASE $VN $HD $HO $COMMON $KD16 $RF --polish --init runs/$3-last --seed "${SEED[$3]}" \
    --out "runs/$2" > "runs/$2.log" 2>&1; }
s_plain() { CUDA_VISIBLE_DEVICES=$1 $PY -I scripts/rescore_nn.py --run runs/$2 --snap-states 6 --skip-test --heldout-randp runs/randp $SPL --out runs/$2-ho > runs/$2-ho.log 2>&1; }
s_lag() { [ -f runs/lagval/HYBRID_OK ] || return 0; CUDA_VISIBLE_DEVICES=$1 $PY -I scripts/rescore_nn.py --run runs/$2 --skip-test --i2v-dir runs/lagval/tables --out runs/$2-vlag > runs/$2-vlag.log 2>&1; }
two() { local fn=$1; shift; while [ $# -gt 0 ]; do $fn 0 $1 & [ $# -gt 1 ] && $fn 1 $2 & wait; shift; [ $# -gt 0 ] && shift; done; }
log "arm D: nn-1341 nn-1342 (GPU 0) nn-1343 nn-1344 (GPU 1)"
ft 0 nn-1341 nn-411 & sleep 60; ft 0 nn-1342 nn-412 & sleep 60; ft 1 nn-1343 nn-413 & sleep 60; ft 1 nn-1344 nn-414 & wait
OK=""; for w in nn-1341 nn-1342 nn-1343 nn-1344; do
  if [ -f runs/$w/val_scores_snap.npy ] && [ -f runs/$w/test_scores_snap.npy ]; then OK="$OK $w"
    log "$w: $($PY -I -c "import json; j = json.load(open('runs/$w/run.json')); print('snap_val', round(j.get('snap_val', 0), 5), 'feed_p', j.get('feed_p_dir'), j.get('feed_p_min'), 'seed', j.get('seed'))" 2>/dev/null); $(grep -m1 ' steps$' runs/$w.log)"
  else log "WARN: $w did not finish ($(tail -1 runs/$w.log | cut -c1-120))"; fi; done
rm -rf runs/nn-411-last runs/nn-412-last runs/nn-413-last runs/nn-414-last
[ -n "$OK" ] || { log "no run finished"; fin; exit 1; }
two s_plain $OK; ho=""; for w in $OK; do [ -f runs/$w-ho/run.json ] && ho="$ho $w"; rm -f runs/$w/snap_states.pt; done
[ -n "$ho" ] && { nice -n 19 env OMP_NUM_THREADS=2 $PY -I $EXP $ho > runs/s74_export.log 2>&1 && { log "plain export ($ho )"; for w in $ho; do rm -rf runs/$w-ho; done; } || log "plain export FAILED"; }
two s_lag $OK
log "free $(freem) MB; ready for pull ($OK )"
t0=$(date +%s)
until [ -f runs/S74_PULLED ]; do [ $(( $(date +%s) - t0 )) -ge 3600 ] && { log "no S74_PULLED within 60 min"; break; }; sleep 30; done
fin
