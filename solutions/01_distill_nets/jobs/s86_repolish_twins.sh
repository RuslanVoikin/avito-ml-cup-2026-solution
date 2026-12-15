#!/bin/bash
# s86 (03.12, DRAFT until the box is agreed): REPLAY of the 36 production polishes WITH --save-snap-states.
# Why: the finals F1 / F2 / F3 use the snapshot-AVERAGED predictions of the polished members nn-671..674, 701..718, 771..774,
# 901..910, but their snapshot weights were never saved (s55 / s58 / s60 / s66; memory avito-reproducibility-audit-1202) -> a
# weights-only rerun by the organisers lands ~ -0.0004 below the submitted final.  Twins nn-3NNN = the same polish of nn-NNN:
# same start state (last snapshot of the base, runs/<base>-last), seed, teacher, inputs, f5 head, hold-out and T masks, read from the
# ORIGINAL's run.json by replay_polish_flags.py (exits 2 on any departure from the shared recipe below -> member skipped).
# Shared recipe = the s58 / s66 command line + --save-snap-states.  Code md5 must be the archive's (nn 3dca47ad / train_nn 85b890df).
# Order: T-polish members (901..910) first, then 701..718, 671..674, 771..774; waves of 4 (2 per GPU), ~50 min per wave.
# After each wave: "S86 HH:MM nn-3NNN: snap_val X (orig Y, d Z) | json diff: none" (recipe keys of run.json vs the original).
# Options (env): S86_EXTRA  extra flags for every twin (a fix from the 03.12 mismatch audit; empty = exact replay)
#                S86_EXPO=1 after the twins, ExPO runs (weight-space extrapolation of the polish, alpha S86_ALPHA, default 2.0) of the
#                           twins in S86_EXPO_SET (default 3907..3910) -> runs/nn-3NNN-x<alpha>, rescored with 6 snapshot states
# End: "S86 HH:MM free ... ready for pull (...)", waits <= 90 min for runs/S86_PULLED, then "S86 DONE".  Snapshot states and the
# runs/<base>-last init dirs STAY on the box (copy them to the archive before the box is stopped: code hand-in + ExPO).
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "S86 $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
fin() { echo "S86 DONE" >> runs/s19_markers.log; }
freem() { df -BM --output=avail /workspace | tail -1 | tr -dc 0-9; }
PY=.venv/bin/python; A=/workspace/agents/main; RP=$A/replay_polish_flags.py; XB=$A/expo_build.py; OJ=runs/orig_json
EXTRA=${S86_EXTRA:-}; EXPO=${S86_EXPO:-0}; ALPHA=${S86_ALPHA:-2.0}; EXPO_SET=${S86_EXPO_SET:-"3907 3908 3909 3910"}
ORDER="901 902 903 904 905 906 907 908 909 910 701 702 703 704 705 706 707 708 709 710 711 712 713 714 715 716 717 718 671 672 673 674 771 772 773 774"
log "armed (pid $$): replay of 36 production polishes with saved snapshot states -> nn-3NNN${EXTRA:+ | EXTRA: $EXTRA}${EXPO:+ | expo $EXPO}"
until ! pgrep -f "[s]cripts/(train|rescore)_nn.py" > /dev/null; do sleep 30; done
[ "$(md5sum < src/avito/nn.py | cut -c1-8)" = 3dca47ad ] && [ "$(md5sum < scripts/train_nn.py | cut -c1-8)" = 85b890df ] \
  || { log "STOP: unexpected code md5 (the archive code must be deployed)"; fin; exit 1; }
[ -f $RP ] || { log "STOP: $RP missing"; fin; exit 1; }
[ -f sample_submission.parquet ] || { log "STOP: sample_submission.parquet missing (train_nn writes a submission at the end)"; fin; exit 1; }
for n in $ORDER; do
  [ -f $OJ/nn-$n.json ] || { log "STOP: $OJ/nn-$n.json missing"; fin; exit 1; }
  [ -e runs/nn-3$n ] && { log "STOP: runs/nn-3$n exists"; fin; exit 1; }
done
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
SHARED="--amp fp16 --ema 0.999 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 2 --lr 1e-4 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states"
COMMON="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --mask-aux 1.0 --hist-mask 0.15"
VN="--i2v-dir runs/multi_clean_tables --i2v-cos 64:192 --xfeat-host --stop-aux 0.3"
flag() { sed -n "s/.*$1 \([^ ]*\).*/\1/p" runs/nn-3$2.flags; }
prep() {   # $1 = original number -> runs/nn-3$1.flags + the init dir of its base
  local n=$1 f init base
  f=$($PY -I $RP $OJ/nn-$n.json 2> runs/nn-3$n.flags.err) || { log "WARN: nn-$n recipe check failed ($(cut -c1-160 runs/nn-3$n.flags.err)) -> skipped"; return 1; }
  echo "$f" > runs/nn-3$n.flags
  [ -d "$(flag --distill $n)" ] || { log "WARN: nn-$n teacher $(flag --distill $n) missing -> skipped"; return 1; }
  [ -d "$(flag --xfeat-dir $n)" ] || { log "WARN: nn-$n xfeat $(flag --xfeat-dir $n) missing -> skipped"; return 1; }
  init=$(flag --init $n); base=${init#runs/}; base=${base%-last}
  [ -f $init/model.pt ] && return 0
  [ -f runs/$base/snap_states.pt ] && [ -f runs/$base/run.json ] || { log "WARN: $base has no snapshot states -> nn-$n skipped"; return 1; }
  mkdir -p $init && cp runs/$base/run.json $init/run.json
  $PY -I -c "import torch; s = torch.load('runs/$base/snap_states.pt', map_location='cpu', weights_only=True); torch.save(s[-1], '$init/model.pt'); print(len(s))" \
    > $init/extract.log 2>&1 || { log "WARN: could not extract the last state of $base -> nn-$n skipped"; rm -rf $init; return 1; }; }
ft() { local gpu=$1 n=$2
  CUDA_VISIBLE_DEVICES=$gpu $PY -I scripts/train_nn.py $ALL $SHARED $COMMON $VN $(cat runs/nn-3$n.flags) $EXTRA --polish --out runs/nn-3$n > runs/nn-3$n.log 2>&1; }
check() {  # snapshot-average val of the twin vs the original + run.json diff on recipe keys
  $PY -I - "$OJ/nn-$1.json" "runs/nn-3$1/run.json" <<'EOF'
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
skip = {"best_val", "history", "last_val", "mean_last_val", "minutes", "snap_val", "snap_val_a", "snap_val_b", "snaplong_val", "snaplong_val_a", "snaplong_val_b"}
diff = {k: (a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if k not in skip and a.get(k) != b.get(k)}
print(f"snap_val {b.get('snap_val', 0):.5f} (orig {a.get('snap_val', 0):.5f}, d {b.get('snap_val', 0) - a.get('snap_val', 0):+.5f}) | json diff: {diff or 'none'}"[:700])
EOF
}
OK=""
wave() { local o ready=() g=0 free need
  free=$(freem); need=$(( $# * 1400 + 500 ))     # snapshot states ~250 MB x 12 / 2 + logs + scores, per run
  [ "${free:-0}" -ge $need ] || { log "WARN: wave ($*) skipped: only ${free} MB free, needs $need"; return 0; }
  for o in "$@"; do prep $o && ready+=($o); done
  [ ${#ready[@]} -gt 0 ] || return 0
  log "wave: ${ready[*]/#/nn-3} (free ${free} MB)"
  for o in "${ready[@]}"; do ft $((g % 2)) $o & g=$((g + 1)); [ $g -lt ${#ready[@]} ] && sleep 60; done; wait
  for o in "${ready[@]}"; do
    if [ -f runs/nn-3$o/val_scores_snap.npy ] && [ -f runs/nn-3$o/test_scores_snap.npy ] && [ -f runs/nn-3$o/snap_states.pt ]; then
      OK="$OK nn-3$o"; log "nn-3$o: $(check $o 2>&1 | tail -1)"
    else log "WARN: nn-3$o did not finish ($(tail -1 runs/nn-3$o.log | cut -c1-140))"; fi
  done; }
set -- $ORDER
while [ $# -gt 0 ]; do w=("$@"); w=("${w[@]:0:4}"); wave "${w[@]}"; shift $(( $# < 4 ? $# : 4 )); done
log "twins done:$OK"
if [ "$EXPO" = 1 ] && [ -f $XB ]; then
  for t in $EXPO_SET; do
    n=${t#3}; [ -f runs/nn-$t/snap_states.pt ] || { log "WARN: expo nn-$t has no states"; continue; }
    init=$(flag --init $n); out=runs/nn-$t-x$ALPHA
    $PY -I $XB runs/nn-$t $init/model.pt $ALPHA $out > $out.build.log 2>&1 || { log "WARN: expo build nn-$t failed ($(tail -1 $out.build.log | cut -c1-120))"; continue; }
    CUDA_VISIBLE_DEVICES=0 $PY -I scripts/rescore_nn.py --run $out --out $out/scores --snap-states 6 > $out.rescore.log 2>&1 \
      && log "expo nn-$t alpha $ALPHA: $(tail -1 $out.rescore.log | cut -c1-160)" || log "WARN: expo rescore nn-$t failed ($(tail -1 $out.rescore.log | cut -c1-120))"
    rm -f $out/snap_states.pt
  done
fi
log "free $(freem) MB; ready for pull ($OK )"
t0=$(date +%s); until [ -f runs/S86_PULLED ] || [ $(( $(date +%s) - t0 )) -ge 5400 ]; do sleep 60; done
fin
