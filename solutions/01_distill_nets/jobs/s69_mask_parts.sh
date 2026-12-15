#!/bin/bash
# s69 (24.11 ~14:00 MSK): which part of arm T carries its gain.
# Three 2-epoch polishes of the bench 411..414 (from their LAST snapshot state, teacher16, lr 1e-4, own seeds), i.e. arm T split up:
#   H nn-951..954  history-vector mask only     --i2v-hist-mask 0.657,0.688,0.757,0.842,0.918,1.0
#   A nn-961..964  candidate-vector mask only   --i2v-age-mask 0.009,0.025,0.50,0.88
#   V nn-971..974  uniform vector dropout 0.3   --i2v-drop 0.3   (research_1123: if V ≈ T the mask structure does not matter)
# Each wave: plain + masked ruler rescoring and export (as s60), then a val-only rescoring with the LAGGED tables of s68
# (runs/lagval/tables, research's "val with natural lag") -> runs/nn-XXX-vlag. Reader: research_1123 lagval_read.py + local n125.
# Chain: after s68's GPU phase ("^S68 HH:MM ready for pull" or "^S68 DONE"); never next to training.
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "S69 $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
fin() { echo "S69 DONE" >> runs/s19_markers.log; }
freem() { df -BM --output=avail /workspace | tail -1 | tr -dc 0-9; }
PY=.venv/bin/python; T=/workspace/agents/research_1119/maskruler; EXP=/workspace/agents/main/export_ruler_cache.py
END=$(( $(date +%s) + 30 * 3600 ))
log "armed (pid $$): T split into H (history mask) 951-954, A (candidate mask) 961-964, V (vector dropout 0.3) 971-974; waits for s68's GPU phase"
until grep -Eq "^S68 [0-9]{2}:[0-9]{2} ready for pull|^S68 DONE" runs/s19_markers.log; do
  [ -f runs/S67_MOVED ] && { log "s67 moved to another box -> s69 not run here"; fin; exit 0; }
  [ "$(date +%s)" -ge "$END" ] && { log "STOP: s68 never reached its pull"; fin; exit 1; }; sleep 60; done
until ! pgrep -f "[s]cripts/(train|rescore)_nn.py|[t]rain_nn_hv.py|[s]core_rulermask|[h]v_run.py" > /dev/null; do sleep 30; done
log "GPUs free"
[ "$(md5sum < src/avito/nn.py | cut -c1-8)" = 3dca47ad ] && [ "$(md5sum < scripts/train_nn.py | cut -c1-8)" = 85b890df ] || { log "STOP: unexpected code md5"; fin; exit 1; }
for f in $T/score_rulermask.py $T/export_ruler_cache_masked.py $EXP; do [ -f $f ] || { log "STOP: $f missing"; fin; exit 1; }; done
for r in nn-951 nn-952 nn-953 nn-954 nn-961 nn-962 nn-963 nn-964 nn-971 nn-972 nn-973 nn-974; do [ -e runs/$r ] && { log "STOP: runs/$r exists"; fin; exit 1; }; done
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
BASE="--amp fp16 --ema 0.999 --eval-every 8000 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states --epochs 2 --lr 1e-4"
KD16="--distill runs/teacher16 --distill-form softmax --distill-weight 2.0"
COMMON="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --mask-aux 1.0 --hist-mask 0.15"
VN="--i2v-dir runs/multi_clean_tables --i2v-cos 64:192 --xfeat-dir /workspace/avito/xfeat_f5n --xfeat-host --stop-aux 0.3"
HD="--f5-head 64 --f5-head-in static"
HO="--holdout-randp runs/randp --holdout-thr 0.5"
declare -A SEED=([nn-411]=3101 [nn-412]=3102 [nn-413]=3103 [nn-414]=3104)
ft() { local gpu=$1 out=$2 base=$3 extra=$4
  CUDA_VISIBLE_DEVICES=$gpu $PY -I scripts/train_nn.py $ALL $BASE $VN $HD $HO $COMMON $KD16 $extra --polish --init runs/$base-last --seed "${SEED[$base]}" \
    --out "runs/$out" > "runs/$out.log" 2>&1; }
s_plain() { CUDA_VISIBLE_DEVICES=$1 $PY -I scripts/rescore_nn.py --run runs/$2 --snap-states 6 --skip-test --heldout-randp runs/randp $SPL --out runs/$2-ho > runs/$2-ho.log 2>&1; }
s_mask() { CUDA_VISIBLE_DEVICES=$1 $PY -I $T/score_rulermask.py -- --run runs/$2 --snap-states 6 --skip-test --heldout-randp runs/randp $SPL --out runs/$2-hom > runs/$2-hom.log 2>&1; }
s_lag() { [ -d runs/lagval/tables ] || return 0
  CUDA_VISIBLE_DEVICES=$1 $PY -I scripts/rescore_nn.py --run runs/$2 --skip-test --i2v-dir runs/lagval/tables --out runs/$2-vlag > runs/$2-vlag.log 2>&1; }
two() { local fn=$1; shift; while [ $# -gt 0 ]; do $fn 0 $1 & [ $# -gt 1 ] && $fn 1 $2 & wait; shift; [ $# -gt 0 ] && shift; done; }
OK=""
arm() { local label=$1 extra=$2; shift 2; local outs=("$@") done_runs="" ho="" hom="" w
  log "arm $label ($extra): ${outs[*]}"
  ft 0 ${outs[0]} nn-411 "$extra" & sleep 60; ft 0 ${outs[1]} nn-412 "$extra" & sleep 60; ft 1 ${outs[2]} nn-413 "$extra" & sleep 60; ft 1 ${outs[3]} nn-414 "$extra" & wait
  for w in "${outs[@]}"; do
    if [ -f runs/$w/val_scores_snap.npy ] && [ -f runs/$w/test_scores_snap.npy ]; then done_runs="$done_runs $w"
      log "$w: $($PY -I -c "import json; j = json.load(open('runs/$w/run.json')); print('snap_val', round(j.get('snap_val', 0), 5), 'polish', j.get('polish'), 'age_mask', j.get('i2v_age_mask'), 'hist_mask', j.get('i2v_hist_mask'), 'i2v_drop', j.get('i2v_drop'), 'init', j.get('init'))" 2>/dev/null)"
    else log "WARN: $w did not finish ($(tail -1 runs/$w.log | cut -c1-120))"; fi
  done
  [ -n "$done_runs" ] || return 0
  two s_plain $done_runs
  for w in $done_runs; do [ -f runs/$w-ho/run.json ] && ho="$ho $w"; done
  [ -n "$ho" ] && { nice -n 19 env OMP_NUM_THREADS=2 $PY -I $EXP $ho > runs/s69_export_$label.log 2>&1 && { log "$label: plain export done ($ho )"; for w in $ho; do rm -rf runs/$w-ho; done; } \
    || log "$label: plain export FAILED ($(tail -1 runs/s69_export_$label.log | cut -c1-150))"; }
  two s_mask $done_runs
  for w in $done_runs; do [ -f runs/$w-hom/run.json ] && hom="$hom $w"; rm -f runs/$w/snap_states.pt; done
  [ -n "$hom" ] && { nice -n 19 env OMP_NUM_THREADS=2 $PY -I $T/export_ruler_cache_masked.py $hom > runs/s69_export_masked_$label.log 2>&1 && { log "$label: masked export done ($hom )"; for w in $hom; do rm -rf runs/$w-hom; done; } \
    || log "$label: masked export FAILED ($(tail -1 runs/s69_export_masked_$label.log | cut -c1-150))"; }
  two s_lag $done_runs
  OK="$OK$done_runs"; log "$label: rescored (plain / masked / lagged val), free $(freem) MB"; }
arm H "--i2v-hist-mask 0.657,0.688,0.757,0.842,0.918,1.0" nn-951 nn-952 nn-953 nn-954
arm A "--i2v-age-mask 0.009,0.025,0.50,0.88" nn-961 nn-962 nn-963 nn-964
arm V "--i2v-drop 0.3" nn-971 nn-972 nn-973 nn-974
rm -rf runs/nn-411-last runs/nn-412-last runs/nn-413-last runs/nn-414-last
log "free $(freem) MB; ready for pull ($OK )"
t0=$(date +%s)
until [ -f runs/S69_PULLED ]; do [ $(( $(date +%s) - t0 )) -ge 3600 ] && { log "no S69_PULLED within 60 min -> release the box"; break; }; sleep 30; done
fin
