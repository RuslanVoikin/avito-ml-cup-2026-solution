#!/bin/bash
# hstale 1-GPU (research_1123 01.12; md5 pins filled in from s24_hstale_1gpu_DRAFT.sh; ONE RTX 5060 Ti with
# 15.48 GiB; REPORT «Дополнения 99-100»).
# STALE POLISH of the full-view GitHub students against plain-polish twins made HERE (no <member>_pol checkpoint survived):
# everything runs one after the other on GPU 0 through ONE driver (hz_stale_polish_member.py):
#     twin  <member>_pol = --stale-dose 0 (bit for bit hz_polish_member.py: 2 epochs from the member's last state, dropout 0, 1e-4 -> 1e-5)
#     arm   <member>_stl = the same with the test-like age-binned mask on the 8 popularity inputs of every training batch
# with the same memory options for both, so a pair differs by the mask alone.
#   order   twin + arm of hz_s961f, twin + arm of hz_s962f -> "aged val" of the pair -> gate (CPU) -> on GO the same for hz_s961, hz_s962
#   memory  --host-table keeps the 9.7 GiB item table of train in host RAM (with AVITO_HOST_INPUTS=1 the card then holds ~7 GiB of data
#           + teacher 0.9 + mask 0.2).  The smoke measures the peak; if it fails with "out of memory" or the peak is above MEM_LIMIT, it is
#           repeated with one more micro-batch (--micro K, gradient accumulation), and the K that passes is used for EVERY run.
# Outputs in artifacts/runs (never replaces anything) and runs/hz_hstale/*.parquet for runs/agents/research_1123/hzstale/stale_read.py;
# markers "HSTALE".  NOT launched by research_1123.  Dry-run in a sandbox (dryrun_hstale_1gpu.out), drivers CPU-smoke-tested (smoke_stale*.out).
#   A           folder with the four hz_stale files (default /workspace/agents/main/hzstale)
#   POLISH      hz_polish_member.py (default /workspace/agents/main/hzpol/hz_polish_member.py, md5 511004ac)
#   AFTER       marker of the job to wait for (default none)
#   MEMBERS     full-view members, in order (default "hz_s961f hz_s962f hz_s961 hz_s962")
#   GATE        1 = stop after the first GATE_AFTER members unless the gate says GO (default 1);  GATE_AFTER  default 2
#   DOSE        mask dose (default 1.0);  SEEDS  aged-val mask seeds (default 0,1)
#   HOST_TABLE  1 = --host-table (default 1; needed below ~20 GiB of card memory)
#   MICRO       first --micro to try (default 1; the smoke raises it up to 4);  MEM_LIMIT  largest accepted peak allocated, GiB (default 13.5)
#   SMOKE_STEPS steps of the smoke (default 200: enough to meet every batch shape);  EPOCHS / LR / LR_END  default 2 / 1e-4 / 1e-5
# Time: 8 runs of 19,968 steps; the smoke prints steps/s and the minutes per run (a 4090 needed 22 min per run).
cd /workspace/hivaze || exit 1
W=HSTALE; w=hstale
log() { echo "$W $(date -u +%H:%M) $*" >> /workspace/avito/runs/s19_markers.log; }
fin() { echo "$W DONE" >> /workspace/avito/runs/s19_markers.log; }
PY=/workspace/hivaze/.venv/bin/python; L=/workspace/avito/runs; R=artifacts/runs; A=${A:-/workspace/agents/main/hzstale}
POLISH=${POLISH:-/workspace/agents/main/hzpol/hz_polish_member.py}; POLISH_MD5=511004ac
DRIVER=$A/hz_stale_polish_member.py; DRIVER_MD5=40f28a80; COMMON=$A/hz_stale_common.py; COMMON_MD5=f926ad70
AGED=$A/hz_masked_val_predict.py; AGED_MD5=e9d5f95f; GATE_PY=$A/hz_stale_gate.py; GATE_MD5=7a006d32
export OMP_NUM_THREADS=12 NUMBA_NUM_THREADS=12 POLARS_MAX_THREADS=12 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset AVITO_ARCH
AFTER=${AFTER:-none}; GATE=${GATE:-1}; GATE_AFTER=${GATE_AFTER:-2}; DOSE=${DOSE:-1.0}; SEEDS=${SEEDS:-0,1}
HOST_TABLE=${HOST_TABLE:-1}; MICRO=${MICRO:-1}; MEM_LIMIT=${MEM_LIMIT:-13.5}; SMOKE_STEPS=${SMOKE_STEPS:-200}
EPOCHS=${EPOCHS:-2}; LR=${LR:-1e-4}; LR_END=${LR_END:-1e-5}
MEMBERS=${MEMBERS:-"hz_s961f hz_s962f hz_s961 hz_s962"}
[ "$HOST_TABLE" = 1 ] && HT="--host-table" || HT=""
END=$(( $(date +%s) + 16 * 3600 )); MARK0=$(wc -l < $L/s19_markers.log)
log "armed (pid $$): stale polish on one GPU ($MEMBERS), twins made here, dose $DOSE, host table $HOST_TABLE, micro from $MICRO, gate $GATE after $GATE_AFTER, after $AFTER"
if [ "$AFTER" != none ]; then
  until tail -n +$((MARK0 + 1)) $L/s19_markers.log | grep -Eq "^$AFTER [0-9]{2}:[0-9]{2} (export: |free ).*ready for pull|^$AFTER DONE"; do
    [ "$(date +%s)" -ge "$END" ] && { log "STOP: $AFTER never finished"; fin; exit 1; }; sleep 60; done
fi
until ! pgrep -f "[0]4_train_member.py|[0]5_build_teacher.py|[h]z_polish_member.py|[h]z_stale_polish_member.py|[h]z_masked_val_predict.py|[s]cripts/(train|rescore)_nn.py|[t]rain_nn_[a-z0-9]*.py|[s]core_rulermask|[a-z0-9]*_run.py" > /dev/null; do sleep 30; done
log "GPU free"
[ "$(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9)" -ge 3 ] || { log "STOP: < 3 GB free"; fin; exit 1; }
same() { [ -f $1 ] && [ "$(md5sum < $1 | cut -c1-8)" = $2 ]; }
same $POLISH $POLISH_MD5 || { log "STOP: $POLISH missing or not md5 $POLISH_MD5"; fin; exit 1; }
for pair in "$DRIVER $DRIVER_MD5" "$COMMON $COMMON_MD5" "$AGED $AGED_MD5" "$GATE_PY $GATE_MD5"; do
  same $pair || { log "STOP: ${pair% *} missing or not md5 ${pair#* }"; fin; exit 1; }; done
have() { [ -s $R/checkpoints/$1.pt ] && [ -s $R/predictions/nn_$1_trainonly_val.npy ] && [ -s $R/predictions/nn_$1_trainonly_test.npy ]; }
taken() { [ -e $R/checkpoints/$1.pt ] || [ -e $R/predictions/nn_$1_trainonly_val.npy ] || [ -e $R/predictions/nn_$1_trainonly_test.npy ]; }
READY=""
for m in $MEMBERS; do
  if [ ! -s $R/checkpoints/$m.pt ]; then log "WARN: no checkpoint of $m -> skipped"
  elif taken ${m}_stl; then log "WARN: ${m}_stl exists -> skipped"
  elif taken ${m}_pol && ! have ${m}_pol; then log "WARN: twin ${m}_pol is incomplete (checkpoint / val / test) -> skipped"
  else READY="$READY $m"; fi
done
[ -n "$READY" ] || { log "STOP: no member to do"; fin; exit 1; }
drive() {  # member [extra driver options]; uses $USE (the --micro the smoke accepted)
  local m=$1; shift
  env AVITO_HOST_INPUTS=1 CUDA_VISIBLE_DEVICES=0 nice -n 0 $PY -I $DRIVER --member $m --device cuda:0 --polish-driver $POLISH --epochs $EPOCHS --lr $LR --lr-end $LR_END --micro $USE $HT "$@"; }
aged() {  # comma list of members, tag -> aged-val predictions, log runs/hstale_aged_<tag>.log
  env AVITO_HOST_INPUTS=1 CUDA_VISIBLE_DEVICES=0 $PY -I $AGED --members $1 --seeds $SEEDS --device cuda:0 --check > $L/${w}_aged_$2.log 2>&1
  log "aged val ($2): $(grep -c -E 'aged val \(seed' $L/${w}_aged_$2.log) files; $(grep -m1 -E 'plain val' $L/${w}_aged_$2.log | cut -c1-110)"; }
peak_of() { grep -m1 -E '^GPU memory: peak allocated' $1 | sed -E 's/.*peak allocated ([0-9.]+) GiB.*/\1/'; }   # empty on a CPU run
# ---- GPU smoke of the ARM of the first member: loading, start score, mask, writers, peak memory, speed; picks --micro
first=$(echo $READY | cut -d' ' -f1); USE=""
[ -s $R/logs/${w}_micro.txt ] && [ "$(cat $R/logs/${w}_micro.txt)" -gt "$MICRO" ] 2>/dev/null && MICRO=$(cat $R/logs/${w}_micro.txt)   # never below an earlier launch
for k in $(seq $MICRO 4); do
  rm -rf $A/smoke; USE=$k
  timeout 3600 env AVITO_HOST_INPUTS=1 CUDA_VISIBLE_DEVICES=0 $PY -I $DRIVER --member $first --device cuda:0 --polish-driver $POLISH --stale-dose $DOSE --micro $k $HT --trial-steps $SMOKE_STEPS --out-dir $A/smoke > $L/${w}_smoke.log 2>&1
  if grep -q "^start check OK" $L/${w}_smoke.log && grep -q "^stale mask installed on train" $L/${w}_smoke.log && [ -s $A/smoke/predictions/nn_${first}_stl_trainonly_val.npy ] && [ -s $A/smoke/predictions/nn_${first}_stl_trainonly_test.npy ]; then
    PEAK=$(peak_of $L/${w}_smoke.log)
    if [ -n "$PEAK" ] && awk -v p="$PEAK" -v l="$MEM_LIMIT" 'BEGIN { exit !(p > l) }' && [ $k -lt 4 ]; then
      log "smoke (micro $k): works, but peak allocated $PEAK GiB is above $MEM_LIMIT -> one more micro-batch"; USE=""; continue; fi
    break
  elif grep -qi "out of memory" $L/${w}_smoke.log && [ $k -lt 4 ]; then
    log "smoke (micro $k): out of memory ($(grep -m1 -i 'out of memory' $L/${w}_smoke.log | cut -c1-140)) -> one more micro-batch"; USE=""
  else
    log "STOP: smoke failed ($first, micro $k): $(grep -m1 -E 'Error|FAILED|error|Killed|refused' $L/${w}_smoke.log | cut -c1-150) | $(tail -n 1 $L/${w}_smoke.log | cut -c1-120)"; rm -rf $A/smoke; fin; exit 1
  fi
done
[ -n "$USE" ] || { log "STOP: no --micro up to 4 fits the card"; rm -rf $A/smoke; fin; exit 1; }
mkdir -p $R/logs; echo $USE > $R/logs/${w}_micro.txt
SPEED=$(grep -m1 -E '^speed:' $L/${w}_smoke.log | sed -E 's/.* ([0-9.]+) steps\/s.*/\1/')
STEPS=$(grep -m1 -oE 'polish: [0-9]+ steps \([0-9]+ per epoch\)' $L/${w}_smoke.log | sed -E 's/.*\(([0-9]+) per epoch\)/\1/')
ETA=$(echo "$SPEED $STEPS $EPOCHS" | awk '$1 > 0 && $2 > 0 { printf "%.0f", $2 * $3 / $1 / 60 }')
log "smoke OK ($first, micro $USE): $(grep -E '^stale mask train' $L/${w}_smoke.log | cut -c1-110); $(grep -E '^GPU memory' $L/${w}_smoke.log | cut -c1-110); $(grep -E '^speed:' $L/${w}_smoke.log | cut -c1-70) -> about ${ETA:-?} min per run"
cp $L/${w}_smoke.log $L/${w}_table.log; rm -rf $A/smoke
# ---- members one after the other: twin (if not there), arm; aged val + gate after the first GATE_AFTER members
DONE_M=""; N=0; PENDING=""; GATED=0
report() {  # result name -> 0 if it finished
  if have $1; then log "$1: $(grep -E '^kept step' $L/${w}_${1#hz_}.log | tail -n 1 | cut -c1-120); $(grep -E '^GPU memory' $L/${w}_${1#hz_}.log | cut -c13-60); $(grep -E '^speed:' $L/${w}_${1#hz_}.log | cut -c1-60)"; return 0
  else log "WARN: $1 did not finish: $(grep -m1 -E 'Error|FAILED|error|Killed|PLAIN polish|out of memory' $L/${w}_${1#hz_}.log | cut -c1-150) | $(tail -n 1 $L/${w}_${1#hz_}.log | cut -c1-100)"; return 1; fi; }
flush_aged() {  # aged val of the members finished since the last call
  [ -n "$PENDING" ] || return 0
  local list=""; for m in $PENDING; do list="$list,${m}_pol,${m}_stl"; done
  WAVE=$((${WAVE:-0} + 1)); aged ${list#,} w$WAVE; }
set -- $READY
while [ $# -gt 0 ]; do
  m=$1; shift
  [ "$(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9)" -ge 2 ] || { log "WARN: < 2 GB free -> remaining members skipped"; break; }
  if have ${m}_pol; then log "twin ${m}_pol exists -> kept"
  else log "run: twin ${m}_pol (plain polish, micro $USE)"; drive $m --stale-dose 0 > $L/${w}_${m#hz_}_pol.log 2>&1
    report ${m}_pol || { log "WARN: no twin -> the arm of $m is skipped"; continue; }; fi
  log "run: arm ${m}_stl (dose $DOSE, micro $USE)"; drive $m --stale-dose $DOSE > $L/${w}_${m#hz_}_stl.log 2>&1
  report ${m}_stl || continue
  DONE_M="$DONE_M $m"; PENDING="$PENDING $m"; N=$((N + 1))
  if [ $N = $GATE_AFTER ] && [ $GATED = 0 ]; then
    flush_aged; G=$(echo $PENDING | tr ' ' ','); PENDING=""; GATED=1
    if [ "$GATE" = 1 ] && [ $# -gt 0 ]; then   # go / stop, CPU, seconds
      $PY -I $GATE_PY $G --seeds $SEEDS > $L/${w}_gate.log 2>&1; log "gate ($G): $(tail -n 1 $L/${w}_gate.log | cut -c1-190)"
      grep -q '^GATE GO' $L/${w}_gate.log || { log "gate: no GO -> the other members are skipped ($*)"; break; }
    fi
  fi
done
flush_aged
# ---- export: plain val / test of arms and twins, aged val of both
MEMBERS="$DONE_M" SEEDS="$SEEDS" OUT="/workspace/avito/runs/hz_$w" $PY -I - <<'PYEOF' > $L/${w}_export.log 2>&1
import os, sys
sys.path.insert(0, "/workspace/hivaze")
import numpy as np, polars as pl
from pathlib import Path
from avito_ranker.data.flatten import read_feeds, read_flat
out = Path(os.environ["OUT"]); out.mkdir(exist_ok=True)
P = Path("/workspace/hivaze/artifacts/runs/predictions")
members = os.environ["MEMBERS"].split(); seeds = os.environ["SEEDS"].split(",")
ids = {}
for split in ("val", "test"):
    feeds = read_feeds(split); sizes = feeds["M"].to_numpy()
    ids[split] = (np.repeat(feeds["feed_id"].to_numpy(), sizes).astype(np.int32), np.asarray(read_flat(split, "cand_item_id", mmap=False)).astype(np.int32))
def write(source, split, name):
    if source.exists() and not (out / name).exists():
        pl.DataFrame({"feed_id": ids[split][0], "item_id": ids[split][1], "score": np.load(source).astype(np.float32)}).write_parquet(out / name)
        print(name, "written")
for m in members:
    for name in (m + "_stl", m + "_pol"):
        for split in ("val", "test"):
            write(P / f"nn_{name}_trainonly_{split}.npy", split, f"{name}_{split}.parquet")
        for s in seeds:
            write(P / f"nn_{name}_agedval_s{s}.npy", "val", f"{name}_agedval_s{s}.parquet")
PYEOF
mkdir -p $L/hz_$w
for m in $DONE_M; do for t in pol stl; do [ -f $L/${w}_${m#hz_}_$t.log ] && cp $L/${w}_${m#hz_}_$t.log $L/hz_$w/; done; [ -f $R/logs/${m}_stl.stale.json ] && cp $R/logs/${m}_stl.stale.json $L/hz_$w/; done
cp $L/${w}_table.log $L/${w}_gate.log $L/${w}_aged_w*.log $R/logs/agedval_table.json $R/logs/${w}_micro.txt $L/hz_$w/ 2>/dev/null
log "export: $(grep -c written $L/${w}_export.log) parquet files ($(tail -n 1 $L/${w}_export.log | cut -c1-100)); ready for pull (hz_$w)"
t0=$(date +%s); until [ -f $L/${W}_PULLED ]; do [ $(( $(date +%s) - t0 )) -ge 3600 ] && { log "no ${W}_PULLED within 60 min"; break; }; sleep 30; done
fin
