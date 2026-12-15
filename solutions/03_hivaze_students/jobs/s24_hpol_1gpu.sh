#!/bin/bash
# hpol 1-GPU (30.11: a box, one RTX 4090; waves run their two members one after the other) from the DRAFT (research_1123 29.11; REPORT «Дополнение 50»).
# POLISH of the 8 GitHub-pipeline students of the record group hz31: 2 epochs from each member's stored last state with dropout 0,
# small step (1e-4 -> 1e-5), the member's own recipe / teacher / batches (driver hz_polish_member.py; no installed file is changed).
# Order = weight in hz31: the two full f5 students hold 0.50, the two popularity-light f5 students 0.25, the as-is four 0.25, so an
# early stop still leaves a usable displacement.  Outputs <member>_pol in artifacts/runs (never replaces anything) and
# runs/hz_hpol/*.parquet for the local reader runs/agents/research_1123/hzpol/hz_polish_compose.py; markers "HPOL".
# NOT launched by research_1123.  Only syntax-checked (bash -n); the driver is CPU-smoke-tested (smoke_polish*.out).
#   A        folder with hz_polish_member.py on the box (default /workspace/agents/main/hzpol)
#   AFTER    marker of the job to wait for (default none)
#   MEMBERS  members to polish, in order (default the 8 students of hz31)
#   GATE     1 = after the first pair run hz_polish_gate.py on val; "GATE STOP" (the pool at the rule lam is below the pool of the
#            originals) skips the other members (default 1; saves ~1.6 h when the polish does not carry over)
#   CONTROL  1 = also the control twins (own dropout kept) of hz_s961f / hz_s962f -> *_con (default 0; + ~30 min)
#   EPOCHS / LR / LR_END  polish length and step size (default 2 / 1e-4 / 1e-5)
# Time on 2 x 4090 (a student ran 118 min for 10 epochs): smoke ~6 min, 4 waves x ~30 min -> ~2.1 h; a gate stop ends it at ~0.6 h.
cd /workspace/hivaze || exit 1
W=HPOL; w=hpol
log() { echo "$W $(date -u +%H:%M) $*" >> /workspace/avito/runs/s19_markers.log; }
fin() { echo "$W DONE" >> /workspace/avito/runs/s19_markers.log; }
PY=/workspace/hivaze/.venv/bin/python; L=/workspace/avito/runs; R=artifacts/runs; A=${A:-/workspace/agents/main/hzpol}
DRIVER=$A/hz_polish_member.py; DRIVER_MD5=511004ac; GATE_PY=$A/hz_polish_gate.py; GATE_MD5=413c7b31
export OMP_NUM_THREADS=12 NUMBA_NUM_THREADS=12 POLARS_MAX_THREADS=12 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset AVITO_ARCH
AFTER=${AFTER:-none}; GATE=${GATE:-1}; CONTROL=${CONTROL:-0}; EPOCHS=${EPOCHS:-2}; LR=${LR:-1e-4}; LR_END=${LR_END:-1e-5}
MEMBERS=${MEMBERS:-"hz_s961f hz_s962f hz_p961f hz_p962f hz_s961 hz_s962 hz_p961 hz_p962"}
END=$(( $(date +%s) + 16 * 3600 )); MARK0=$(wc -l < $L/s19_markers.log)
log "armed (pid $$): polish of the GitHub students ($MEMBERS), $EPOCHS epochs, step $LR -> $LR_END, gate $GATE, control $CONTROL, after $AFTER"
if [ "$AFTER" != none ]; then
  until tail -n +$((MARK0 + 1)) $L/s19_markers.log | grep -Eq "^$AFTER [0-9]{2}:[0-9]{2} (export: |free ).*ready for pull|^$AFTER DONE"; do
    [ "$(date +%s)" -ge "$END" ] && { log "STOP: $AFTER never finished"; fin; exit 1; }; sleep 60; done
fi
until ! pgrep -f "[0]4_train_member.py|[0]5_build_teacher.py|[h]z_polish_member.py|[s]cripts/(train|rescore)_nn.py|[t]rain_nn_[a-z]*.py|[s]core_rulermask|[a-z]*_run.py" > /dev/null; do sleep 30; done
log "GPUs free"
[ "$(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9)" -ge 3 ] || { log "STOP: < 3 GB free"; fin; exit 1; }
[ -f $DRIVER ] && [ "$(md5sum < $DRIVER | cut -c1-8)" = $DRIVER_MD5 ] || { log "STOP: $DRIVER missing or not md5 $DRIVER_MD5"; fin; exit 1; }
[ "$GATE" != 1 ] || { [ -f $GATE_PY ] && [ "$(md5sum < $GATE_PY | cut -c1-8)" = $GATE_MD5 ]; } || { log "STOP: $GATE_PY missing or not md5 $GATE_MD5"; fin; exit 1; }
taken() { [ -e $R/checkpoints/$1.pt ] || [ -e $R/predictions/nn_$1_trainonly_val.npy ] || [ -e $R/predictions/nn_$1_trainonly_test.npy ]; }
READY=""
for m in $MEMBERS; do
  if [ ! -s $R/checkpoints/$m.pt ]; then log "WARN: no checkpoint of $m -> skipped"
  elif taken ${m}_pol; then log "WARN: ${m}_pol exists -> skipped"
  else READY="$READY $m"; fi
done
[ -n "$READY" ] || { log "STOP: no member to polish"; fin; exit 1; }
polish() {  # GPU member [extra driver options] -> log runs/hpol_<member without hz_><tag>.log
  local gpu=$1 m=$2; shift 2
  env AVITO_HOST_INPUTS=1 CUDA_VISIBLE_DEVICES=$gpu nice -n 0 $PY -I $DRIVER --member $m --device cuda:0 --epochs $EPOCHS --lr $LR --lr-end $LR_END "$@"; }
# ---- GPU smoke: 40 steps of the first member, outputs outside the run folder; checks loading, the start score and the writers
first=$(echo $READY | cut -d' ' -f1); rm -rf $A/smoke
timeout 1800 env AVITO_HOST_INPUTS=1 CUDA_VISIBLE_DEVICES=0 $PY -I $DRIVER --member $first --device cuda:0 --trial-steps 40 --out-dir $A/smoke > $L/${w}_smoke.log 2>&1
if grep -q "^start check OK" $L/${w}_smoke.log && [ -s $A/smoke/predictions/nn_${first}_pol_trainonly_val.npy ] && [ -s $A/smoke/predictions/nn_${first}_pol_trainonly_test.npy ]; then
  log "smoke OK ($first): $(grep -E '^start: val_ndcg' $L/${w}_smoke.log | cut -c1-90); $(grep -E '^dropout:' $L/${w}_smoke.log | cut -c1-80); $(grep -E '^step 40/40' $L/${w}_smoke.log | cut -c1-90)"
else
  log "STOP: smoke failed ($first): $(grep -m1 -E 'Error|FAILED|error|Killed' $L/${w}_smoke.log | cut -c1-150) | $(tail -n 1 $L/${w}_smoke.log | cut -c1-120)"; rm -rf $A/smoke; fin; exit 1
fi
rm -rf $A/smoke
# ---- waves of two (GPU 0 + GPU 1)
DONE_M=""; WAVE=0
report() {  # result name
  if [ -s $R/predictions/nn_$1_trainonly_val.npy ] && [ -s $R/predictions/nn_$1_trainonly_test.npy ]; then DONE_M="$DONE_M $1"
    log "$1: $(grep -E '^kept step' $L/${w}_${1#hz_}.log | tail -n 1 | cut -c1-150)"
  else log "WARN: $1 did not finish: $(grep -m1 -E 'Error|FAILED|error|Killed' $L/${w}_${1#hz_}.log | cut -c1-150) | $(tail -n 1 $L/${w}_${1#hz_}.log | cut -c1-100)"; fi; }
set -- $READY
while [ $# -gt 0 ]; do
  m0=$1; m1=${2:-}; shift; [ -n "$m1" ] && shift
  [ "$(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9)" -ge 2 ] || { log "WARN: < 2 GB free -> remaining members skipped"; break; }
  log "wave: ${m0}_pol${m1:+ then ${m1}_pol} (one GPU, one after the other)"
  polish 0 $m0 > $L/${w}_${m0#hz_}_pol.log 2>&1
  if [ -n "$m1" ]; then polish 0 $m1 > $L/${w}_${m1#hz_}_pol.log 2>&1; fi
  report ${m0}_pol; [ -n "$m1" ] && report ${m1}_pol
  WAVE=$((WAVE + 1))
  if [ $WAVE = 1 ] && [ "$GATE" = 1 ] && [ $# -gt 0 ]; then   # go / stop on the first pair, CPU, seconds
    G=""; for m in $m0 $m1; do [ -s $R/predictions/nn_${m}_pol_trainonly_val.npy ] && G="$G,$m"; done; G=${G#,}
    if [ -n "$G" ]; then $PY -I $GATE_PY $G > $L/${w}_gate.log 2>&1; log "gate ($G): $(tail -n 1 $L/${w}_gate.log | cut -c1-170)"
      grep -q '^GATE GO' $L/${w}_gate.log || { log "gate: no GO -> the other members are skipped ($*)"; break; }
    else log "gate: the first pair did not finish -> the other members are skipped ($*)"; break; fi
  fi
done
# ---- optional control twins: the same continuation with the member's own dropout
if [ "$CONTROL" = 1 ]; then
  c0=hz_s961f; c1=hz_s962f
  if [ -s $R/checkpoints/$c0.pt ] && [ -s $R/checkpoints/$c1.pt ] && ! taken ${c0}_con && ! taken ${c1}_con; then
    log "control: ${c0}_con (GPU 0) / ${c1}_con (GPU 1)"
    polish 0 $c0 --keep-dropout > $L/${w}_${c0#hz_}_con.log 2>&1
    polish 0 $c1 --keep-dropout > $L/${w}_${c1#hz_}_con.log 2>&1
    report ${c0}_con; report ${c1}_con
  else log "control: not run (checkpoints missing or results exist)"; fi
fi
# ---- export
MEMBERS="$DONE_M" OUT="/workspace/avito/runs/hz_$w" $PY -I - <<'PYEOF' > $L/${w}_export.log 2>&1
import os, sys
sys.path.insert(0, "/workspace/hivaze")
import numpy as np, polars as pl
from pathlib import Path
from avito_ranker.data.flatten import read_feeds, read_flat
out = Path(os.environ["OUT"]); out.mkdir(exist_ok=True)
for split in ("val", "test"):
    feeds = read_feeds(split); sizes = feeds["M"].to_numpy()
    fid = np.repeat(feeds["feed_id"].to_numpy(), sizes); item = read_flat(split, "cand_item_id", mmap=False)
    for m in os.environ["MEMBERS"].split():
        f = Path(f"/workspace/hivaze/artifacts/runs/predictions/nn_{m}_trainonly_{split}.npy")
        if f.exists():
            pl.DataFrame({"feed_id": fid.astype(np.int32), "item_id": np.asarray(item).astype(np.int32), "score": np.load(f).astype(np.float32)}).write_parquet(out / f"{m}_{split}.parquet")
            print(split, m, "written")
PYEOF
mkdir -p $L/hz_$w
for m in $DONE_M; do [ -f $L/${w}_${m#hz_}.log ] && cp $L/${w}_${m#hz_}.log $L/hz_$w/; done
cp $L/${w}_smoke.log $L/${w}_gate.log $L/hz_$w/ 2>/dev/null
log "export: $(grep -c written $L/${w}_export.log) parquet files ($(tail -n 1 $L/${w}_export.log | cut -c1-100)); ready for pull (hz_$w)"
t0=$(date +%s); until [ -f $L/${W}_PULLED ]; do [ $(( $(date +%s) - t0 )) -ge 3600 ] && { log "no ${W}_PULLED within 60 min"; break; }; sleep 30; done
fin
