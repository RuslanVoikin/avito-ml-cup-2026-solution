#!/bin/bash
# s67 (24.11 ~10:10 MSK): vector masks FROM SCRATCH + the s64 order-aux polish.
# Why: arm T (2-epoch polish with test-faithful vector masks) improved the blend (#148, #151);
#   the masked ruler says a missing vector costs every model ≈ −0.010 and polish-time masks recover only +0.0035 of it.
# Phase 1 (≈ 1 h): POLISH the s64 order-aux twins (nn-861..864, from their LAST snapshot state, extracted by w64x on the box into
#   runs/nn-86x-last) with the arm-P recipe (2 ep, lr 1e-4, teacher16, --polish) + order-aux kept at its end weight 0.1 -> nn-941..944
#   (hv code: hv_run patched train_nn_hv.py). Public test later = member swap P4 (671-674) -> 941-944 in 120's S31 slot.
# Phase 2 (≈ 8.5 h): FROM-SCRATCH twins of 411..414 with the T masks (--i2v-age-mask / --i2v-hist-mask, train chunks only) on the
#   411-414 hold-out recipe (teacher16 KD, 12 epochs, masked SSL 0.15, f5 head, hold-out randomized feeds), own seeds 3201..3204
#   -> nn-921..924; plain + masked ruler rescoring (keep the last snapshot state for phase 3).
# Phase 3 (≈ 1.5 h): POLISH 921..924 with the same masks (= arm T recipe on the new twins) -> nn-931..934; plain + masked ruler.
# Reads (local n124): masked ruler 921-924 vs O4 411-414 and 931-934 vs T4 771-774 (both sides masked-trained -> the masked ruler is
#   fair here); public = member swap of P4 / T4 in the record blends. Original code for phases 2-3; md5 checked.
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "S67 $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
fin() { echo "S67 DONE" >> runs/s19_markers.log; }
freem() { df -BM --output=avail /workspace | tail -1 | tr -dc 0-9; }
PY=.venv/bin/python
T=/workspace/agents/research_1119/maskruler; EXP=/workspace/agents/main/export_ruler_cache.py; HV=/workspace/agents/main/hv
AFTER=${S67_AFTER:-S64}; END=$(( $(date +%s) + 24 * 3600 ))
log "armed (pid $$): OA polish 941-944, mask-from-scratch twins 921-924, their mask polish 931-934; waits for $AFTER DONE"
until grep -q "^$AFTER DONE" runs/s19_markers.log; do [ "$(date +%s)" -ge "$END" ] && { log "STOP: $AFTER never finished"; fin; exit 1; }; sleep 60; done
# migration window (move only if a good offer turns up between s64 and s67): runs/S67_GO = start now; runs/S67_HOLD = keep
# waiting (copy to a new box in progress); runs/S67_MOVED = exit without running (s67 runs on the new box; this box's finalizer then stops
# it). Neither within S67_GATE_MIN (default 30) minutes -> start here. On the new box launch with S67_NOGATE=1.
if [ -z "${S67_NOGATE:-}" ]; then
  log "$AFTER done; migration window: up to ${S67_GATE_MIN:-30} min for runs/S67_GO / S67_HOLD / S67_MOVED"; t0=$(date +%s)
  until [ -f runs/S67_GO ]; do
    [ -f runs/S67_MOVED ] && { log "S67_MOVED: s67 runs on the new box, nothing done here"; exit 0; }
    [ -f runs/S67_HOLD ] || [ $(( $(date +%s) - t0 )) -lt $(( ${S67_GATE_MIN:-30} * 60 )) ] || break
    [ "$(date +%s)" -ge "$END" ] && { log "STOP: window never closed"; fin; exit 1; }; sleep 20; done
  [ -f runs/S67_MOVED ] && { log "S67_MOVED: s67 runs on the new box, nothing done here"; exit 0; }
  log "window closed ($( [ -f runs/S67_GO ] && echo GO || echo timeout)) -> s67 runs on this box"
fi
until ! pgrep -f "[s]cripts/(train|rescore)_nn.py|[t]rain_nn_hv.py|[s]core_rulermask|[h]v_run.py" > /dev/null; do sleep 30; done
log "$AFTER done, GPUs free"
[ "$(md5sum < src/avito/nn.py | cut -c1-8)" = 3dca47ad ] && [ "$(md5sum < scripts/train_nn.py | cut -c1-8)" = 85b890df ] || { log "STOP: unexpected code md5"; fin; exit 1; }
for f in $T/score_rulermask.py $T/export_ruler_cache_masked.py $EXP $HV/hv_run.py $HV/train_nn_hv.py $HV/nn_hv.py; do [ -f $f ] || { log "STOP: $f missing"; fin; exit 1; }; done
for r in nn-921 nn-922 nn-923 nn-924 nn-931 nn-932 nn-933 nn-934 nn-941 nn-942 nn-943 nn-944; do [ -e runs/$r ] && { log "STOP: runs/$r exists"; fin; exit 1; }; done
free=$(freem); [ "${free:-0}" -ge 6000 ] || { log "STOP: only ${free} MB free (need 6000)"; fin; exit 1; }
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
SPL=$(for d in data/compact/train_*_*; do printf -- "--score-split %s " "$d"; done)
KD16="--distill runs/teacher16 --distill-form softmax --distill-weight 2.0"
COMMON="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --mask-aux 1.0 --hist-mask 0.15"
VN="--i2v-dir runs/multi_clean_tables --i2v-cos 64:192 --xfeat-dir /workspace/avito/xfeat_f5n --xfeat-host --stop-aux 0.3"
HD="--f5-head 64 --f5-head-in static"
HO="--holdout-randp runs/randp --holdout-thr 0.5"
TM="--i2v-age-mask 0.009,0.025,0.50,0.88 --i2v-hist-mask 0.657,0.688,0.757,0.842,0.918,1.0"
PBASE="--amp fp16 --ema 0.999 --eval-every 8000 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states --epochs 2 --lr 1e-4"
s_plain() { CUDA_VISIBLE_DEVICES=$1 $PY -I scripts/rescore_nn.py --run runs/$2 --snap-states 6 --skip-test --heldout-randp runs/randp $SPL --out runs/$2-ho > runs/$2-ho.log 2>&1; }
s_mask() { CUDA_VISIBLE_DEVICES=$1 $PY -I $T/score_rulermask.py -- --run runs/$2 --snap-states 6 --skip-test --heldout-randp runs/randp $SPL --out runs/$2-hom > runs/$2-hom.log 2>&1; }
hv_plain() { CUDA_VISIBLE_DEVICES=$1 $PY -I $HV/hv_run.py patched scripts/rescore_nn.py --run runs/$2 --snap-states 6 --skip-test --heldout-randp runs/randp $SPL --out runs/$2-ho > runs/$2-ho.log 2>&1; }
hv_mask() { CUDA_VISIBLE_DEVICES=$1 $PY -I $HV/hv_run.py patched $T/score_rulermask.py -- --run runs/$2 --snap-states 6 --skip-test --heldout-randp runs/randp $SPL --out runs/$2-hom > runs/$2-hom.log 2>&1; }
two() { local fn=$1; shift; while [ $# -gt 0 ]; do $fn 0 $1 & [ $# -gt 1 ] && $fn 1 $2 & wait; shift; [ $# -gt 0 ] && shift; done; }
info() { $PY -I -c "import json; j = json.load(open('runs/$1/run.json')); print('snap_val', round(j.get('snap_val', 0), 5), 'polish', j.get('polish'), 'init', j.get('init'), 'age_mask', j.get('i2v_age_mask'), 'order_aux', j.get('order_aux'), 'seed', j.get('seed'))" 2>/dev/null; }
# read_wave LABEL PLAINFN MASKFN KEEP_STATES runs...: rescoring on both rulers + export; KEEP_STATES=1 keeps snap_states.pt (phase 3 needs them)
read_wave() { local label=$1 pf=$2 mf=$3 keep=$4; shift 4; local done_runs="" ho="" hom="" w
  for w in "$@"; do if [ -f runs/$w/val_scores_snap.npy ] && [ -f runs/$w/test_scores_snap.npy ]; then done_runs="$done_runs $w"; log "$w: $(info $w)"
    else log "WARN: $w did not finish ($(tail -1 runs/$w.log | cut -c1-120))"; fi; done
  [ -n "$done_runs" ] || return 0
  two $pf $done_runs
  for w in $done_runs; do [ -f runs/$w-ho/run.json ] && ho="$ho $w"; done
  [ -n "$ho" ] && { nice -n 19 env OMP_NUM_THREADS=2 $PY -I $EXP $ho > runs/s67_export_$label.log 2>&1 && { log "$label: plain export done ($ho )"; for w in $ho; do rm -rf runs/$w-ho; done; } \
    || log "$label: plain export FAILED ($(tail -1 runs/s67_export_$label.log | cut -c1-150))"; }
  two $mf $done_runs
  for w in $done_runs; do [ -f runs/$w-hom/run.json ] && hom="$hom $w"; [ "$keep" = 1 ] || rm -f runs/$w/snap_states.pt; done
  [ -n "$hom" ] && { nice -n 19 env OMP_NUM_THREADS=2 $PY -I $T/export_ruler_cache_masked.py $hom > runs/s67_export_masked_$label.log 2>&1 && { log "$label: masked export done ($hom )"; for w in $hom; do rm -rf runs/$w-hom; done; } \
    || log "$label: masked export FAILED ($(tail -1 runs/s67_export_masked_$label.log | cut -c1-150))"; }
  OK="$OK$done_runs"; log "$label: rescored, exported (free $(freem) MB)"; }
OK=""
# ---- phase 1: order-aux polish (only the twins whose last state was extracted)
declare -A OAS=([nn-941]=nn-861 [nn-942]=nn-862 [nn-943]=nn-863 [nn-944]=nn-864); declare -A SEEDOA=([nn-861]=3101 [nn-862]=3102 [nn-863]=3103 [nn-864]=3104)
oa() { local gpu=$1 o=$2 b=${OAS[$2]}
  CUDA_VISIBLE_DEVICES=$gpu $PY -I $HV/hv_run.py patched $HV/train_nn_hv.py $ALL $PBASE $VN $HD $HO $COMMON $KD16 --order-aux 0.1 --polish --init runs/$b-last \
    --seed "${SEEDOA[$b]}" --out runs/$o > runs/$o.log 2>&1; }
P1=(); for o in nn-941 nn-942 nn-943 nn-944; do [ -f runs/${OAS[$o]}-last/model.pt ] && P1+=($o) || log "WARN: runs/${OAS[$o]}-last missing -> $o skipped"; done
if [ ${#P1[@]} -gt 0 ]; then
  log "phase 1: order-aux polish ${P1[*]}"; g=0
  for o in "${P1[@]}"; do oa $((g / 2 % 2)) $o & g=$((g + 1)); sleep 60; done; wait
  read_wave OA hv_plain hv_mask 0 "${P1[@]}"
fi
# ---- phase 2: mask-from-scratch twins of 411..414
R=(nn-921 nn-922 nn-923 nn-924); SEEDS=(3201 3202 3203 3204); GPUS=(0 0 1 1)
KD12="--amp fp16 --ema 0.999 $KD16 --eval-every 8000 --epochs 12 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states"
run() { local i=$1
  CUDA_VISIBLE_DEVICES=${GPUS[$i]} $PY -I scripts/train_nn.py $ALL $KD12 $VN $HD $HO $TM --cross-layers 4 --hist-layers 3 --d 192 $COMMON \
    --seed "${SEEDS[$i]}" --out "runs/${R[$i]}" > "runs/${R[$i]}.log" 2>&1; }
log "phase 2: mask-from-scratch twins ${R[*]} (2 per GPU)"
run 0 & sleep 60; run 1 & sleep 60; run 2 & sleep 60; run 3 & wait
read_wave MS s_plain s_mask 1 "${R[@]}"
# ---- phase 3: mask polish of the new twins (arm T recipe)
declare -A MP=([nn-931]=nn-921 [nn-932]=nn-922 [nn-933]=nn-923 [nn-934]=nn-924); declare -A SEEDM=([nn-921]=3201 [nn-922]=3202 [nn-923]=3203 [nn-924]=3204)
P3=(); for o in nn-931 nn-932 nn-933 nn-934; do b=${MP[$o]}
  if [ -f runs/$b/snap_states.pt ]; then mkdir -p runs/$b-last && cp runs/$b/run.json runs/$b-last/run.json \
    && $PY -I -c "import torch; s = torch.load('runs/$b/snap_states.pt', map_location='cpu', weights_only=True); torch.save(s[-1], 'runs/$b-last/model.pt')" \
    && P3+=($o) || log "WARN: could not extract the last state of $b"; rm -f runs/$b/snap_states.pt
  else log "WARN: runs/$b/snap_states.pt missing -> $o skipped"; fi; done
mp() { local gpu=$1 o=$2 b=${MP[$2]}
  CUDA_VISIBLE_DEVICES=$gpu $PY -I scripts/train_nn.py $ALL $PBASE $VN $HD $HO $COMMON $KD16 $TM --polish --init runs/$b-last --seed "${SEEDM[$b]}" \
    --out runs/$o > runs/$o.log 2>&1; }
if [ ${#P3[@]} -gt 0 ]; then
  log "phase 3: mask polish ${P3[*]}"; g=0
  for o in "${P3[@]}"; do mp $((g / 2 % 2)) $o & g=$((g + 1)); sleep 60; done; wait
  read_wave MP s_plain s_mask 0 "${P3[@]}"
fi
for b in nn-861 nn-862 nn-863 nn-864 nn-921 nn-922 nn-923 nn-924; do rm -rf runs/$b-last; done
log "free $(freem) MB; ready for pull ($OK )"
t0=$(date +%s)
until [ -f runs/S67_PULLED ]; do [ $(( $(date +%s) - t0 )) -ge 3600 ] && { log "no S67_PULLED within 60 min -> release the box"; break; }; sleep 30; done
fin
