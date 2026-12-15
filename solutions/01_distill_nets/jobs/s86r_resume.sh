#!/bin/bash
# s86r (07.12): RESUME of s86 (jobs/s86_repolish_twins.sh, md5 09fd2776) after the credit stop
# of 07.12 05:13 MSK.  The first run finished waves 1-5 (nn-3901..3910, nn-3701..3710: run.json + val/test snapshot scores +
# snap_states.pt); wave 6 (nn-3711..3714) died a few minutes before its end.
#   - every twin with all four files is kept as finished (its check line is logged if the markers do not have one yet);
#   - any other existing runs/nn-3NNN (+ .log / .flags) is MOVED to runs/s86_partial/<stamp>/ (nothing is deleted);
#   - the rest is replayed with exactly the s86 recipe (same flags, same replay_polish_flags.py), waves of 4 (2 per GPU).
# Same markers as s86 ("S86 ..." in runs/s19_markers.log), so jobs/local/s86_pull.sh works unchanged: the final
# "S86 HH:MM free N MB; ready for pull ( ... )" lists ALL finished twins (old + new); waits <= 90 min for runs/S86_PULLED, then
# "S86 DONE".  Snapshot states and the runs/<base>-last init dirs stay on the box (the puller copies the twins to the archive).
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "S86 $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
fin() { echo "S86 DONE" >> runs/s19_markers.log; }
freem() { df -BM --output=avail /workspace | tail -1 | tr -dc 0-9; }
PY=.venv/bin/python; A=/workspace/agents/main; RP=$A/replay_polish_flags.py; OJ=runs/orig_json
EXTRA=${S86_EXTRA:-}
ORDER="901 902 903 904 905 906 907 908 909 910 701 702 703 704 705 706 707 708 709 710 711 712 713 714 715 716 717 718 671 672 673 674 771 772 773 774"
log "resume armed (pid $$): finish the replay of the 36 production polishes with saved snapshot states -> nn-3NNN${EXTRA:+ | EXTRA: $EXTRA}"
until ! pgrep -f "[s]cripts/(train|rescore)_nn.py" > /dev/null; do sleep 30; done
[ "$(md5sum < src/avito/nn.py | cut -c1-8)" = 3dca47ad ] && [ "$(md5sum < scripts/train_nn.py | cut -c1-8)" = 85b890df ] \
  || { log "STOP: unexpected code md5 (the archive code must be deployed)"; fin; exit 1; }
[ -f $RP ] || { log "STOP: $RP missing"; fin; exit 1; }
[ -f sample_submission.parquet ] || { log "STOP: sample_submission.parquet missing (train_nn writes a submission at the end)"; fin; exit 1; }
rm -f runs/S86_PULLED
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
done3() { [ -f runs/nn-3$1/run.json ] && [ -f runs/nn-3$1/val_scores_snap.npy ] && [ -f runs/nn-3$1/test_scores_snap.npy ] && [ -f runs/nn-3$1/snap_states.pt ]; }
OK=""; TODO=""; MOVED=""; P=runs/s86_partial/$(date -u +%m%d%H%M)
for n in $ORDER; do
  [ -f $OJ/nn-$n.json ] || { log "STOP: $OJ/nn-$n.json missing"; fin; exit 1; }
  if done3 $n; then
    OK="$OK nn-3$n"
    grep -q "^S86 [0-9:]* nn-3$n: snap_val" runs/s19_markers.log || log "nn-3$n: $(check $n 2>&1 | tail -1)"
    continue
  fi
  if [ -e runs/nn-3$n ] || [ -e runs/nn-3$n.log ]; then
    mkdir -p $P || { log "STOP: cannot create $P"; fin; exit 1; }
    for x in runs/nn-3$n runs/nn-3$n.log runs/nn-3$n.flags runs/nn-3$n.flags.err; do [ -e $x ] && mv $x $P/; done
    [ -e runs/nn-3$n ] && { log "STOP: could not move the partial runs/nn-3$n"; fin; exit 1; }
    MOVED="$MOVED nn-3$n"
  fi
  TODO="$TODO $n"
done
log "resume: $(echo $OK | wc -w) finished kept; to run:$(for n in $TODO; do printf ' nn-3%s' $n; done)${MOVED:+ | partial moved to $P:$MOVED}"
wave() { local o ready=() g=0 free need
  free=$(freem); need=$(( $# * 1400 + 500 ))     # snapshot states + logs + scores, per run
  [ "${free:-0}" -ge $need ] || { log "WARN: wave ($*) skipped: only ${free} MB free, needs $need"; return 0; }
  for o in "$@"; do prep $o && ready+=($o); done
  [ ${#ready[@]} -gt 0 ] || return 0
  log "wave: ${ready[*]/#/nn-3} (free ${free} MB)"
  for o in "${ready[@]}"; do ft $((g % 2)) $o & g=$((g + 1)); [ $g -lt ${#ready[@]} ] && sleep 60; done; wait
  for o in "${ready[@]}"; do
    if done3 $o; then OK="$OK nn-3$o"; log "nn-3$o: $(check $o 2>&1 | tail -1)"
    else log "WARN: nn-3$o did not finish ($(tail -1 runs/nn-3$o.log | cut -c1-140))"; fi
  done; }
set -- $TODO
while [ $# -gt 0 ]; do w=("$@"); w=("${w[@]:0:4}"); wave "${w[@]}"; shift $(( $# < 4 ? $# : 4 )); done
log "twins done:$OK"
log "free $(freem) MB; ready for pull ($OK )"
t0=$(date +%s); until [ -f runs/S86_PULLED ] || [ $(( $(date +%s) - t0 )) -ge 5400 ]; do sleep 60; done
fin
