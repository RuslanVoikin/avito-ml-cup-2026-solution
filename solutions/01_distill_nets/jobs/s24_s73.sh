#!/bin/bash
# s73 (25.11 ~16:40 MSK; box:
# jobs/s24_s73.sh): randomness audit — do the FIXED random draws (f5 pool, T mask) cost ensemble diversity / generalisation?
# 2-epoch polishes of the bench 411..414 (last snapshot state; s69 recipe: teacher16, lr 1e-4):
#   F1 nn-1301..1304  f5 pool seed 1 (xfeat_f5n_s1), seeds 3101-3104  (= P4 671-674 except the pool draw)
#   F0 nn-1311..1314  f5 pool seed 0 (xfeat_f5n),    seeds 3111-3114  (control: 4 more models on the same pool)
#   TR nn-1321..1324  T masks REDRAWN per epoch and per model (train_nn_redraw.py MASK_REDRAW=1), seeds 3101-3104 (= T4 771-774 except the draw)
#   T0 nn-1331..1334  T masks with the fixed draw (original code), seeds 3111-3114 (control: 4 more T models)
# Reads (runs/agents/main/session_1125/randomness_read.py): P4 ∪ F1 vs P4 ∪ F0 and T4 ∪ TR vs T4 ∪ T0 (diversity) + single-model quality;
# f5 arms judged on VAL (same val inputs for every pool), T arms on the LMr ruler (flags independent of the T draw) and lagged val.
# Per wave: train 4 (2 per GPU) -> plain ruler (--snap-states 6) + export -> LMr ruler (single state) + export -> lagged val -> snap states removed.
# Waits for s72's GPU work and w73's checked xfeat_f5n_s1; never next to other GPU jobs.
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "S73 $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
fin() { echo "S73 DONE" >> runs/s19_markers.log; }
freem() { df -BM --output=avail /workspace | tail -1 | tr -dc 0-9; }
PY=.venv/bin/python; EXP=/workspace/agents/main/export_ruler_cache.py; LM=/workspace/agents/main/lm; RD=/workspace/agents/main/redraw/train_nn_redraw.py
END=$(( $(date +%s) + 30 * 3600 ))
log "armed (pid $$): randomness audit F1/F0 (f5 pool) + TR/T0 (T mask draw), 16 polishes; waits for s72's GPU work and xfeat_f5n_s1"
until grep -Eq "^S72 [0-9]{2}:[0-9]{2} free .*ready for pull \(|^S72 DONE" runs/s19_markers.log && grep -Eq "^W73 [0-9]{2}:[0-9]{2} (xfeat_f5n_s1 done|STOP)" runs/s19_markers.log \
      && grep -Eq "^S74 [0-9]{2}:[0-9]{2} free .*ready for pull \(|^S74 DONE" runs/s19_markers.log; do  # 25.11 ~17:15: s74 (arm D) runs first
  [ "$(date +%s)" -ge "$END" ] && { log "STOP: s72 / w73 never finished"; fin; exit 1; }; sleep 60; done
F5OK=1; grep -Eq "^W73 [0-9]{2}:[0-9]{2} xfeat_f5n_s1 done .*: 10 files, val identical yes, test identical yes, train differs" runs/s19_markers.log \
  || { F5OK=0; log "WARN: xfeat_f5n_s1 missing or failed its checks -> the f5 waves are skipped, the T waves run"; }
until ! pgrep -f "[s]cripts/(train|rescore)_nn.py|[t]rain_nn_hv.py|[t]rain_nn_valft.py|[t]rain_nn_nx.py|[t]rain_nn_redraw.py|[s]core_rulermask|[h]v_run.py|[n]x_run.py" > /dev/null; do sleep 30; done
log "GPUs free"
[ "$(md5sum < src/avito/nn.py | cut -c1-8)" = 3dca47ad ] && [ "$(md5sum < scripts/train_nn.py | cut -c1-8)" = 85b890df ] && [ "$(md5sum < $RD | cut -c1-8)" = 33bf98cd ] \
  || { log "STOP: unexpected code md5"; fin; exit 1; }
for r in 1301 1302 1303 1304 1311 1312 1313 1314 1321 1322 1323 1324 1331 1332 1333 1334; do [ -e runs/nn-$r ] && { log "STOP: runs/nn-$r exists"; fin; exit 1; }; done
free=$(freem); [ "${free:-0}" -ge 3000 ] || { log "STOP: only ${free} MB free"; fin; exit 1; }
for b in nn-411 nn-412 nn-413 nn-414; do
  [ -f runs/$b/snap_states.pt ] || { log "STOP: runs/$b/snap_states.pt missing"; fin; exit 1; }
  mkdir -p runs/$b-last && cp runs/$b/run.json runs/$b-last/run.json
  $PY -I -c "import torch; s = torch.load('runs/$b/snap_states.pt', map_location='cpu', weights_only=True); torch.save(s[-1], 'runs/$b-last/model.pt')" \
    > runs/$b-last/extract.log 2>&1 || { log "STOP: could not extract the last state of $b"; fin; exit 1; }
done
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
SPL=$(for d in data/compact/train_*_*; do printf -- "--score-split %s " "$d"; done)
BASE="--amp fp16 --ema 0.999 --eval-every 8000 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states --epochs 2 --lr 1e-4"
KD16="--distill runs/teacher16 --distill-form softmax --distill-weight 2.0"
COMMON="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --mask-aux 1.0 --hist-mask 0.15"
HD="--f5-head 64 --f5-head-in static"
HO="--holdout-randp runs/randp --holdout-thr 0.5"
TM="--i2v-age-mask 0.009,0.025,0.50,0.88 --i2v-hist-mask 0.657,0.688,0.757,0.842,0.918,1.0"
vn() { echo "--i2v-dir runs/multi_clean_tables --i2v-cos 64:192 --xfeat-dir $1 --xfeat-host --stop-aux 0.3"; }
# ft GPU OUT BASE SEED XDIR TRAINER REDRAW EXTRA
ft() { CUDA_VISIBLE_DEVICES=$1 MASK_REDRAW=$7 $PY -I $6 $ALL $BASE $(vn $5) $HD $HO $COMMON $KD16 $8 --polish --init runs/$3-last --seed $4 \
    --out "runs/$2" > "runs/$2.log" 2>&1; }
s_plain() { CUDA_VISIBLE_DEVICES=$1 $PY -I scripts/rescore_nn.py --run runs/$2 --snap-states 6 --skip-test --heldout-randp runs/randp $SPL --out runs/$2-ho > runs/$2-ho.log 2>&1; }
s_lmr() { [ -f runs/lm_mask_ruler/OK ] || return 0; CUDA_VISIBLE_DEVICES=$1 $PY -I $LM/score_rulermask_lm.py --flags runs/lm_mask_ruler -- --run runs/$2 --skip-test --heldout-randp runs/randp $SPL --out runs/$2-holmr > runs/$2-holmr.log 2>&1; }
s_lag() { [ -f runs/lagval/HYBRID_OK ] || return 0; CUDA_VISIBLE_DEVICES=$1 $PY -I scripts/rescore_nn.py --run runs/$2 --skip-test --i2v-dir runs/lagval/tables --out runs/$2-vlag > runs/$2-vlag.log 2>&1; }
two() { local fn=$1; shift; while [ $# -gt 0 ]; do $fn 0 $1 & [ $# -gt 1 ] && $fn 1 $2 & wait; shift; [ $# -gt 0 ] && shift; done; }
OK=""
# wave LABEL XDIR TRAINER REDRAW "EXTRA" OUT1..4 SEED1..4
wave() { local label=$1 xdir=$2 trainer=$3 redraw=$4 extra=$5; shift 5; local outs=($1 $2 $3 $4) seeds=($5 $6 $7 $8) w done_runs="" ho="" lmr=""
  log "wave $label: ${outs[*]} seeds ${seeds[*]} (xfeat $(basename $xdir), redraw $redraw)"
  ft 0 ${outs[0]} nn-411 ${seeds[0]} $xdir $trainer $redraw "$extra" & sleep 60; ft 0 ${outs[1]} nn-412 ${seeds[1]} $xdir $trainer $redraw "$extra" & sleep 60
  ft 1 ${outs[2]} nn-413 ${seeds[2]} $xdir $trainer $redraw "$extra" & sleep 60; ft 1 ${outs[3]} nn-414 ${seeds[3]} $xdir $trainer $redraw "$extra" & wait
  for w in "${outs[@]}"; do
    if [ -f runs/$w/val_scores_snap.npy ] && [ -f runs/$w/test_scores_snap.npy ]; then done_runs="$done_runs $w"
      log "$w: $($PY -I -c "import json; j = json.load(open('runs/$w/run.json')); print('snap_val', round(j.get('snap_val', 0), 5), 'xfeat', j.get('xfeat_dir'), 'age_mask', j.get('i2v_age_mask'), 'seed', j.get('seed'))" 2>/dev/null); redraw $(grep -c mask_redraw runs/$w.log)"
    else log "WARN: $w did not finish ($(tail -1 runs/$w.log | cut -c1-120))"; fi; done
  [ -n "$done_runs" ] || return 0
  two s_plain $done_runs; for w in $done_runs; do [ -f runs/$w-ho/run.json ] && ho="$ho $w"; done
  [ -n "$ho" ] && { nice -n 19 env OMP_NUM_THREADS=2 $PY -I $EXP $ho > runs/s73_export_$label.log 2>&1 && { for w in $ho; do rm -rf runs/$w-ho; done; } || log "$label: plain export FAILED"; }
  for w in $done_runs; do rm -f runs/$w/snap_states.pt; done
  two s_lmr $done_runs; for w in $done_runs; do [ -f runs/$w-holmr/run.json ] && lmr="$lmr $w"; done
  [ -n "$lmr" ] && { LM_FLAGS=/workspace/avito/runs/lm_mask_ruler LM_OUT=/workspace/agents/main/ruler_cache_lmr LM_SUFFIX=-holmr nice -n 19 env OMP_NUM_THREADS=2 \
      $PY -I $LM/export_ruler_cache_lm.py $lmr > runs/s73_export_lmr_$label.log 2>&1 && { for w in $lmr; do rm -rf runs/$w-holmr; done; } || log "$label: LMr export FAILED"; }
  two s_lag $done_runs
  OK="$OK$done_runs"; log "$label: done (plain:$ho | LMr:$lmr), free $(freem) MB"; }
if [ $F5OK = 1 ]; then
  wave F1 /workspace/avito/xfeat_f5n_s1 scripts/train_nn.py 0 "" nn-1301 nn-1302 nn-1303 nn-1304 3101 3102 3103 3104
  wave F0 /workspace/avito/xfeat_f5n scripts/train_nn.py 0 "" nn-1311 nn-1312 nn-1313 nn-1314 3111 3112 3113 3114
fi
wave TR /workspace/avito/xfeat_f5n $RD 1 "$TM" nn-1321 nn-1322 nn-1323 nn-1324 3101 3102 3103 3104
wave T0 /workspace/avito/xfeat_f5n scripts/train_nn.py 0 "$TM" nn-1331 nn-1332 nn-1333 nn-1334 3111 3112 3113 3114
rm -rf runs/nn-411-last runs/nn-412-last runs/nn-413-last runs/nn-414-last
log "free $(freem) MB; ready for pull ($OK )"
t0=$(date +%s)
until [ -f runs/S73_PULLED ]; do [ $(( $(date +%s) - t0 )) -ge 3600 ] && { log "no S73_PULLED within 60 min -> release the box"; break; }; sleep 30; done
fin
