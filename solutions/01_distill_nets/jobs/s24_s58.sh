#!/bin/bash
# s58 (23.11 ~11:55 MSK): POLISH the 18
# production members. Evidence (s55 bench, hold-out S31 family, n109): polish4 − control4 = +0.00070 ± 0.00016 plain ruler (t 8.8),
# +0.00077 masked (t 8.2), val +0.00063 ± 0.00032; continuation alone +0.0004 → polish vs original ≈ +0.001 (val +0.00096).
# Per member: final snapshot state -> runs/<m>-last (model.pt + run.json), then 2 epochs from it (lr 1e-4 -> 1e-5) with --polish (dropout 0,
# no history masking) and the member's own recipe (teacher, xfeat dir, f5 head, hold-out, seed: polish_flags.py checks the common recipe);
# NO snapshot states saved (production members are not read on the ruler) -> ≈ 72 MB per run.
# Names nn-701..718: 701/702 = HEADS 292/294, 703-706 = S31 331-334, 707/708 = F5R 311/313, 709/710 = F5N 312/314, 711-714 = F5N 401-404
#   (all 124), 715-718 = F5N-full 451-454 (161 / X1). Waves of 4 (2 per GPU), 124's members first; a wave starts only with enough free disk
#   (4 runs ≈ 460 MB incl. init dirs + 200 MB margin), else it is skipped. After every wave: "S58 HH:MM <run>: snap_val ..." lines.
# End: "S58 HH:MM free ... ready for pull (...)", waits <= 60 min for runs/S58_PULLED, then S58 DONE.
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "S58 $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
fin() { echo "S58 DONE" >> runs/s19_markers.log; }
freem() { df -BM --output=avail /workspace | tail -1 | tr -dc 0-9; }
PY=.venv/bin/python; FLAGS=/workspace/agents/main/polish_flags.py
declare -A SRC=([nn-701]=nn-292 [nn-702]=nn-294 [nn-703]=nn-331 [nn-704]=nn-332 [nn-705]=nn-333 [nn-706]=nn-334 [nn-707]=nn-311 [nn-708]=nn-313
                [nn-709]=nn-312 [nn-710]=nn-314 [nn-711]=nn-401 [nn-712]=nn-402 [nn-713]=nn-403 [nn-714]=nn-404 [nn-715]=nn-451 [nn-716]=nn-452
                [nn-717]=nn-453 [nn-718]=nn-454)
log "armed (pid $$): polish of the 18 production members -> nn-701..718 (124 first), waits for GPUs free"
until ! pgrep -f "[s]cripts/(train|rescore)_nn.py|[s]core_rulermask" > /dev/null; do sleep 30; done
[ "$(md5sum < src/avito/nn.py | cut -c1-8)" = 3dca47ad ] && [ "$(md5sum < scripts/train_nn.py | cut -c1-8)" = 85b890df ] \
  || { log "STOP: unexpected code md5 (the original code must be deployed)"; fin; exit 1; }
[ -f $FLAGS ] || { log "STOP: $FLAGS missing"; fin; exit 1; }
for o in "${!SRC[@]}"; do [ -e runs/$o ] && { log "STOP: runs/$o exists"; fin; exit 1; }; done
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
BASE="--amp fp16 --ema 0.999 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 2 --lr 1e-4 --fast --end-bias --snap-evals 6 --snap-evals-long 12"
COMMON="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --mask-aux 1.0 --hist-mask 0.15"
VN="--i2v-dir runs/multi_clean_tables --i2v-cos 64:192 --xfeat-host --stop-aux 0.3"
prep() { local o=$1 m=${SRC[$1]}
  [ -f runs/$m/snap_states.pt ] && [ -f runs/$m/run.json ] || { log "WARN: $m has no snapshot states -> $o skipped"; return 1; }
  $PY -I $FLAGS runs/$m/run.json > runs/$o.flags 2> runs/$o.flags.err || { log "WARN: $m recipe check failed ($(cut -c1-150 runs/$o.flags.err)) -> $o skipped"; return 1; }
  mkdir -p runs/$m-last && cp runs/$m/run.json runs/$m-last/run.json
  $PY -I -c "import torch; s = torch.load('runs/$m/snap_states.pt', map_location='cpu', weights_only=True); torch.save(s[-1], 'runs/$m-last/model.pt'); print(len(s))" \
    > runs/$m-last/extract.log 2>&1 || { log "WARN: could not extract the last state of $m -> $o skipped"; rm -rf runs/$m-last; return 1; }; }
ft() { local gpu=$1 o=$2 m=${SRC[$2]}
  CUDA_VISIBLE_DEVICES=$gpu $PY -I scripts/train_nn.py $ALL $BASE $COMMON $VN $(cat runs/$o.flags) --polish --init runs/$m-last --out runs/$o > runs/$o.log 2>&1; }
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
      log "$o: $($PY -I -c "import json; j = json.load(open('runs/$o/run.json')); print('snap_val', round(j.get('snap_val', 0), 5), 'polish', j.get('polish'), 'init', j.get('init'), 'distill', j.get('distill'), 'seed', j.get('seed'))" 2>/dev/null)"
    else log "WARN: $o did not finish ($(tail -1 runs/$o.log | cut -c1-120))"; fi
    rm -rf runs/${SRC[$o]}-last
  done; }
wave w1 nn-701 nn-702 nn-703 nn-704
wave w2 nn-705 nn-706 nn-707 nn-708
wave w3 nn-709 nn-710 nn-711 nn-712
wave w4 nn-713 nn-714 nn-715 nn-716
wave w5 nn-717 nn-718
log "free $(freem) MB; ready for pull ($OK )"
t0=$(date +%s)
until [ -f runs/S58_PULLED ]; do [ $(( $(date +%s) - t0 )) -ge 3600 ] && { log "no S58_PULLED within 60 min -> go on"; break; }; sleep 30; done
fin
