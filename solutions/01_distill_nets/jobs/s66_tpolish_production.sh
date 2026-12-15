#!/bin/bash
# s66 (24.11 ~01:05 MSK; after #148: 123 = 122 + bench T direction): T-POLISH of the 10
# production members of the record 120 (161 base): the s58 production polish recipe (own teacher / xfeat / head / seed via polish_flags.py,
# 2 epochs lr 1e-4, --polish) PLUS the s60 arm-T test-faithful vector masks
#   --i2v-age-mask 0.009,0.025,0.50,0.88 --i2v-hist-mask 0.657,0.688,0.757,0.842,0.918,1.0   (train chunks only; val / test unmasked)
# so T-pol − pol (s58 nn-701..706, 715..718) isolates the mask effect ON THE PRODUCTION MEMBERS (bench transplants transfer only ≈ half).
# Names: nn-901/902 = HEADS 292/294, 903-906 = S31 331-334, 907-910 = F5N-full 451-454. Waves of 4 (2 per GPU) + 2; no snapshot states.
# Replaces s65 (V / D postponed, not cancelled: jobs/s65_valft_randpolish.sh stays for a later night). s64 now waits for S66 DONE.
# End: "S66 HH:MM free ... ready for pull (...)", waits <= 60 min for runs/S66_PULLED, then S66 DONE.
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "S66 $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
fin() { echo "S66 DONE" >> runs/s19_markers.log; }
freem() { df -BM --output=avail /workspace | tail -1 | tr -dc 0-9; }
PY=.venv/bin/python; FLAGS=/workspace/agents/main/polish_flags.py
declare -A SRC=([nn-901]=nn-292 [nn-902]=nn-294 [nn-903]=nn-331 [nn-904]=nn-332 [nn-905]=nn-333 [nn-906]=nn-334
                [nn-907]=nn-451 [nn-908]=nn-452 [nn-909]=nn-453 [nn-910]=nn-454)
AFTER=${S66_AFTER:-S63}; END=$(( $(date +%s) + 20 * 3600 ))
log "armed (pid $$): T-polish (vector masks) of the 10 production members -> nn-901..910, waits for $AFTER DONE"
until grep -q "^$AFTER DONE" runs/s19_markers.log; do [ "$(date +%s)" -ge "$END" ] && { log "STOP: $AFTER never finished"; fin; exit 1; }; sleep 60; done
until ! pgrep -f "[s]cripts/(train|rescore)_nn.py|[s]core_rulermask|[h]v_run.py" > /dev/null; do sleep 30; done
log "$AFTER done, GPUs free"
[ "$(md5sum < src/avito/nn.py | cut -c1-8)" = 3dca47ad ] && [ "$(md5sum < scripts/train_nn.py | cut -c1-8)" = 85b890df ] \
  || { log "STOP: unexpected code md5 (the original code must be deployed)"; fin; exit 1; }
[ -f $FLAGS ] || { log "STOP: $FLAGS missing"; fin; exit 1; }
for o in "${!SRC[@]}"; do [ -e runs/$o ] && { log "STOP: runs/$o exists"; fin; exit 1; }; done
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
BASE="--amp fp16 --ema 0.999 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 2 --lr 1e-4 --fast --end-bias --snap-evals 6 --snap-evals-long 12"
COMMON="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --mask-aux 1.0 --hist-mask 0.15"
VN="--i2v-dir runs/multi_clean_tables --i2v-cos 64:192 --xfeat-host --stop-aux 0.3"
TMASK="--i2v-age-mask 0.009,0.025,0.50,0.88 --i2v-hist-mask 0.657,0.688,0.757,0.842,0.918,1.0"
prep() { local o=$1 m=${SRC[$1]}
  [ -f runs/$m/snap_states.pt ] && [ -f runs/$m/run.json ] || { log "WARN: $m has no snapshot states -> $o skipped"; return 1; }
  $PY -I $FLAGS runs/$m/run.json > runs/$o.flags 2> runs/$o.flags.err || { log "WARN: $m recipe check failed ($(cut -c1-150 runs/$o.flags.err)) -> $o skipped"; return 1; }
  mkdir -p runs/$m-last && cp runs/$m/run.json runs/$m-last/run.json
  $PY -I -c "import torch; s = torch.load('runs/$m/snap_states.pt', map_location='cpu', weights_only=True); torch.save(s[-1], 'runs/$m-last/model.pt'); print(len(s))" \
    > runs/$m-last/extract.log 2>&1 || { log "WARN: could not extract the last state of $m -> $o skipped"; rm -rf runs/$m-last; return 1; }; }
ft() { local gpu=$1 o=$2 m=${SRC[$2]}
  CUDA_VISIBLE_DEVICES=$gpu $PY -I scripts/train_nn.py $ALL $BASE $COMMON $VN $(cat runs/$o.flags) $TMASK --polish --init runs/$m-last --out runs/$o > runs/$o.log 2>&1; }
OK=""
wave() { local label=$1; shift; local o free need ready=() g=0
  free=$(freem); need=$(( $# * 115 + 200 ))
  [ "${free:-0}" -ge $need ] || { log "WARN: $label skipped ($*): only ${free} MB free, needs $need"; return 0; }
  for o in "$@"; do prep $o && ready+=($o); done
  [ ${#ready[@]} -gt 0 ] || return 0
  log "$label: ${ready[*]} (free ${free} MB)"
  for o in "${ready[@]}"; do ft $((g % 2)) $o & g=$((g + 1)); [ $g -lt ${#ready[@]} ] && sleep 60; done; wait
  for o in "${ready[@]}"; do
    if [ -f runs/$o/val_scores_snap.npy ] && [ -f runs/$o/test_scores_snap.npy ]; then OK="$OK $o"
      log "$o: $($PY -I -c "import json; j = json.load(open('runs/$o/run.json')); print('snap_val', round(j.get('snap_val', 0), 5), 'polish', j.get('polish'), 'init', j.get('init'), 'distill', j.get('distill'), 'age_mask', j.get('i2v_age_mask'))" 2>/dev/null)"
    else log "WARN: $o did not finish ($(tail -1 runs/$o.log | cut -c1-120))"; fi
    rm -rf runs/${SRC[$o]}-last
  done; }
wave w1 nn-901 nn-902 nn-903 nn-904
wave w2 nn-905 nn-906 nn-907 nn-908
wave w3 nn-909 nn-910
log "free $(freem) MB; ready for pull ($OK )"
t0=$(date +%s)
until [ -f runs/S66_PULLED ]; do [ $(( $(date +%s) - t0 )) -ge 3600 ] && { log "no S66_PULLED within 60 min -> go on"; break; }; sleep 30; done
fin
