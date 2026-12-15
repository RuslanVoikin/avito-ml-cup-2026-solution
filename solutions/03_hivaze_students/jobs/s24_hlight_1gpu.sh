#!/bin/bash
# hlight 1-GPU (06.12; the night re-polish for reproducibility, research_1123
# «Дополнение 128»): re-make the PLAIN polish of the 4 popularity-light GitHub students (hz_p961f hz_p962f hz_p961 hz_p962) WITH their
# checkpoints kept, on the storage box (one RTX 5060 Ti, 15.48 GiB).  Their 30.11 polish (Spain 4090, runs/hz_hpol) is in
# the finals' GitHub group, but its checkpoints died with the Spain box.  Copy of s24_hstale_1gpu.sh (a7fe56c5) reduced to the twin step:
#     twin <member>_pol = hz_stale_polish_member.py --stale-dose 0 = bit for bit hz_polish_member.py (2 epochs from the member's last
#     state, dropout 0, 1e-4 -> 1e-5, polish seed = member seed + 7000), --host-table (item table in host RAM) and --micro K as the
#     01.12 twins of the full students, which reproduced the 30.11 polish (corr 0.99999).
# Also checks that the 4 full-student twins of 01.12 (hz_s961f_pol hz_s962f_pol hz_s961_pol hz_s962_pol) still have checkpoint + val + test.
# Outputs: artifacts/runs/{checkpoints,predictions,logs} (never replaces anything) and /workspace/avito/runs/hz_hlight/*.parquet
# (<member>_pol_{val,test}.parquet, the format of runs/hz_hpol, read by rebuild_finals_from_twins.py --gh-twins).  Markers "HLIGHT".
#   MEMBERS  default "hz_p961f hz_p962f hz_p961 hz_p962";  HOST_TABLE default 1;  MICRO first micro to try (default 1);
#   MEM_LIMIT largest accepted peak allocated GiB (default 13.5);  SMOKE_STEPS default 200;  EPOCHS / LR / LR_END default 2 / 1e-4 / 1e-5
cd /workspace/hivaze || exit 1
W=HLIGHT; w=hlight
log() { echo "$W $(date -u +%H:%M) $*" >> /workspace/avito/runs/s19_markers.log; }
fin() { echo "$W DONE" >> /workspace/avito/runs/s19_markers.log; }
PY=/workspace/hivaze/.venv/bin/python; L=/workspace/avito/runs; R=artifacts/runs; A=${A:-/workspace/agents/main/hzstale}
POLISH=${POLISH:-/workspace/agents/main/hzpol/hz_polish_member.py}; POLISH_MD5=511004ac
DRIVER=$A/hz_stale_polish_member.py; DRIVER_MD5=40f28a80; COMMON=$A/hz_stale_common.py; COMMON_MD5=f926ad70
export OMP_NUM_THREADS=12 NUMBA_NUM_THREADS=12 POLARS_MAX_THREADS=12 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset AVITO_ARCH
HOST_TABLE=${HOST_TABLE:-1}; MICRO=${MICRO:-1}; MEM_LIMIT=${MEM_LIMIT:-13.5}; SMOKE_STEPS=${SMOKE_STEPS:-200}
EPOCHS=${EPOCHS:-2}; LR=${LR:-1e-4}; LR_END=${LR_END:-1e-5}
MEMBERS=${MEMBERS:-"hz_p961f hz_p962f hz_p961 hz_p962"}; OLD="hz_s961f_pol hz_s962f_pol hz_s961_pol hz_s962_pol"
[ "$HOST_TABLE" = 1 ] && HT="--host-table" || HT=""
log "armed (pid $$): plain polish twins with checkpoints on one GPU ($MEMBERS), host table $HOST_TABLE, micro from $MICRO"
until ! pgrep -f "[0]4_train_member.py|[0]5_build_teacher.py|[h]z_polish_member.py|[h]z_stale_polish_member.py|[h]z_masked_val_predict.py|[s]cripts/(train|rescore)_nn.py|[t]rain_nn_[a-z0-9]*.py|[s]core_rulermask|[a-z0-9]*_run.py" > /dev/null; do sleep 30; done
log "GPU free"
[ "$(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9)" -ge 3 ] || { log "STOP: < 3 GB free"; fin; exit 1; }
same() { [ -f $1 ] && [ "$(md5sum < $1 | cut -c1-8)" = $2 ]; }
for pair in "$POLISH $POLISH_MD5" "$DRIVER $DRIVER_MD5" "$COMMON $COMMON_MD5"; do
  same $pair || { log "STOP: ${pair% *} missing or not md5 ${pair#* }"; fin; exit 1; }; done
have() { [ -s $R/checkpoints/$1.pt ] && [ -s $R/predictions/nn_$1_trainonly_val.npy ] && [ -s $R/predictions/nn_$1_trainonly_test.npy ]; }
taken() { [ -e $R/checkpoints/$1.pt ] || [ -e $R/predictions/nn_$1_trainonly_val.npy ] || [ -e $R/predictions/nn_$1_trainonly_test.npy ]; }
for o in $OLD; do
  if have $o; then log "kept twin $o: checkpoint $(du -m $R/checkpoints/$o.pt | cut -f1) MB md5 $(md5sum < $R/checkpoints/$o.pt | cut -c1-8)"
  else log "WARN: twin $o of 01.12 is NOT complete (checkpoint / val / test)"; fi
done
READY=""
for m in $MEMBERS; do
  if [ ! -s $R/checkpoints/$m.pt ]; then log "WARN: no checkpoint of $m -> skipped"
  elif have ${m}_pol; then log "twin ${m}_pol exists -> kept"
  elif taken ${m}_pol; then log "WARN: twin ${m}_pol is incomplete (checkpoint / val / test) -> skipped (look before deleting)"
  else READY="$READY $m"; fi
done
drive() {  # member [extra driver options]; uses $USE (the --micro the smoke accepted)
  local m=$1; shift
  env AVITO_HOST_INPUTS=1 CUDA_VISIBLE_DEVICES=0 nice -n 0 $PY -I $DRIVER --member $m --device cuda:0 --polish-driver $POLISH --epochs $EPOCHS --lr $LR --lr-end $LR_END --micro $USE $HT "$@"; }
peak_of() { grep -m1 -E '^GPU memory: peak allocated' $1 | sed -E 's/.*peak allocated ([0-9.]+) GiB.*/\1/'; }
DONE_M=""
if [ -n "$READY" ]; then
  # ---- GPU smoke of the first member's twin: loading, start score, writers, peak memory, speed; picks --micro
  first=$(echo $READY | cut -d' ' -f1); USE=""
  for k in $(seq $MICRO 4); do
    rm -rf $A/smoke_hlight; USE=$k
    timeout 3600 env AVITO_HOST_INPUTS=1 CUDA_VISIBLE_DEVICES=0 $PY -I $DRIVER --member $first --device cuda:0 --polish-driver $POLISH --stale-dose 0 --micro $k $HT --trial-steps $SMOKE_STEPS --out-dir $A/smoke_hlight > $L/${w}_smoke.log 2>&1
    if grep -q "^start check OK" $L/${w}_smoke.log && [ -s $A/smoke_hlight/predictions/nn_${first}_pol_trainonly_val.npy ] && [ -s $A/smoke_hlight/predictions/nn_${first}_pol_trainonly_test.npy ]; then
      PEAK=$(peak_of $L/${w}_smoke.log)
      if [ -n "$PEAK" ] && awk -v p="$PEAK" -v l="$MEM_LIMIT" 'BEGIN { exit !(p > l) }' && [ $k -lt 4 ]; then
        log "smoke (micro $k): works, but peak allocated $PEAK GiB is above $MEM_LIMIT -> one more micro-batch"; USE=""; continue; fi
      break
    elif grep -qi "out of memory" $L/${w}_smoke.log && [ $k -lt 4 ]; then
      log "smoke (micro $k): out of memory ($(grep -m1 -i 'out of memory' $L/${w}_smoke.log | cut -c1-140)) -> one more micro-batch"; USE=""
    else
      log "STOP: smoke failed ($first, micro $k): $(grep -m1 -E 'Error|FAILED|error|Killed|refused' $L/${w}_smoke.log | cut -c1-150) | $(tail -n 1 $L/${w}_smoke.log | cut -c1-120)"; rm -rf $A/smoke_hlight; fin; exit 1
    fi
  done
  [ -n "$USE" ] || { log "STOP: no --micro up to 4 fits the card"; rm -rf $A/smoke_hlight; fin; exit 1; }
  log "smoke OK ($first, micro $USE): $(grep -E '^start: val_ndcg' $L/${w}_smoke.log | cut -c1-90); $(grep -E '^dropout:' $L/${w}_smoke.log | cut -c1-70); $(grep -E '^GPU memory' $L/${w}_smoke.log | cut -c1-90); $(grep -E '^speed:' $L/${w}_smoke.log | cut -c1-70)"
  rm -rf $A/smoke_hlight
  # ---- twins one after the other
  for m in $READY; do
    [ "$(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9)" -ge 2 ] || { log "WARN: < 2 GB free -> remaining members skipped"; break; }
    log "run: twin ${m}_pol (plain polish, micro $USE)"; drive $m --stale-dose 0 > $L/${w}_${m#hz_}_pol.log 2>&1
    if have ${m}_pol; then DONE_M="$DONE_M $m"
      log "${m}_pol: $(grep -E '^kept step' $L/${w}_${m#hz_}_pol.log | tail -n 1 | cut -c1-120); $(grep -E '^GPU memory' $L/${w}_${m#hz_}_pol.log | cut -c13-60); checkpoint md5 $(md5sum < $R/checkpoints/${m}_pol.pt | cut -c1-8)"
    else log "WARN: ${m}_pol did not finish: $(grep -m1 -E 'Error|FAILED|error|Killed|PLAIN polish|out of memory' $L/${w}_${m#hz_}_pol.log | cut -c1-150) | $(tail -n 1 $L/${w}_${m#hz_}_pol.log | cut -c1-100)"; fi
  done
fi
for m in $MEMBERS; do have ${m}_pol && case " $DONE_M " in *" $m "*) ;; *) DONE_M="$DONE_M $m";; esac; done
# ---- export: plain val / test of the light twins (the 4 full-student twins are local already: runs/hz_hstale)
EXPORT=""; for m in $DONE_M; do EXPORT="$EXPORT ${m}_pol"; done
NAMES="$EXPORT" OUT="/workspace/avito/runs/hz_$w" $PY -I - <<'PYEOF' > $L/${w}_export.log 2>&1
import os, sys
sys.path.insert(0, "/workspace/hivaze")
import numpy as np, polars as pl
from pathlib import Path
from avito_ranker.data.flatten import read_feeds, read_flat
out = Path(os.environ["OUT"]); out.mkdir(exist_ok=True)
P = Path("/workspace/hivaze/artifacts/runs/predictions")
ids = {}
for split in ("val", "test"):
    feeds = read_feeds(split); sizes = feeds["M"].to_numpy()
    ids[split] = (np.repeat(feeds["feed_id"].to_numpy(), sizes).astype(np.int32), np.asarray(read_flat(split, "cand_item_id", mmap=False)).astype(np.int32))
for name in os.environ["NAMES"].split():
    for split in ("val", "test"):
        src, dst = P / f"nn_{name}_trainonly_{split}.npy", out / f"{name}_{split}.parquet"
        if src.exists() and not dst.exists():
            pl.DataFrame({"feed_id": ids[split][0], "item_id": ids[split][1], "score": np.load(src).astype(np.float32)}).write_parquet(dst)
            print(dst.name, "written")
PYEOF
mkdir -p $L/hz_$w
for m in $DONE_M; do [ -f $L/${w}_${m#hz_}_pol.log ] && cp $L/${w}_${m#hz_}_pol.log $L/hz_$w/; done
cp $L/${w}_smoke.log $L/hz_$w/ 2>/dev/null
( cd $R/checkpoints && for n in $EXPORT $OLD; do [ -f $n.pt ] && md5sum $n.pt; done ) > $L/hz_$w/checkpoints_md5.txt
log "export: $(grep -c written $L/${w}_export.log) parquet files ($(tail -n 1 $L/${w}_export.log | cut -c1-100)); light twins:$DONE_M; ready for pull (hz_$w)"
t0=$(date +%s); until [ -f $L/${W}_PULLED ]; do [ $(( $(date +%s) - t0 )) -ge 3600 ] && { log "no ${W}_PULLED within 60 min"; break; }; sleep 30; done
fin
