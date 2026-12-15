#!/bin/bash
# h0b (26.11 ~20:30 MSK):
# replaces h0's GPU stage (h0 was killed while it waited for s78; its CPU stage — download, flatten, features —
# is done). hivaze feeds the RAW f5 of the candidate row but not the f5 forward echo (our F5N / T15 signal), which its authors classed as a
# leak. Pair with the same seed 951: hz_t951 = hivaze as is (GPU 0), hz_t951f = hivaze + OUR 19 xfeat_f5n columns as pre-computed inputs
# (GPU 1, recipe teacher_hard_label_noenc_f5n). CPU now: f5n inputs into the feature cache (rows checked item by item) + a CPU smoke on val.
# If the inputs / smoke fail, or the f5n run dies within 60 min, GPU 1 trains hz_t952 (as is) instead. Outputs as h0: runs/hz_stage0/
# *.parquet (+ logs); puller: local n135.
cd /workspace/hivaze || exit 1
log() { echo "H0 $(date -u +%H:%M) $*" >> /workspace/avito/runs/s19_markers.log; }
fin() { echo "H0 DONE" >> /workspace/avito/runs/s19_markers.log; }
freeg() { df -BG --output=avail /workspace | tail -1 | tr -dc 0-9; }
PY=/workspace/hivaze/.venv/bin/python; L=/workspace/avito/runs; A=/workspace/agents/main/hivaze
export OMP_NUM_THREADS=12 NUMBA_NUM_THREADS=12 POLARS_MAX_THREADS=12 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
END=$(( $(date +%s) + 24 * 3600 )); MARK0=$(wc -l < $L/s19_markers.log)
log "h0b armed (pid $$): f5n inputs + CPU smoke now; pair hz_t951 (as is) / hz_t951f (+ our f5 dynamics) after s78's GPU work"
F5N=0
if [ "$(freeg)" -lt 35 ]; then log "only $(freeg) GB free: no f5n inputs -> GPU 1 will train hz_t952 (as is)"
elif CUDA_VISIBLE_DEVICES= nice -n 10 $PY -I $A/hz_f5n_features.py > $L/h0_f5n_features.log 2>&1; then
  log "f5n inputs: $(grep -c ': written' $L/h0_f5n_features.log) splits written ($(grep -o -E '(val|test|train): [0-9,]+ rows, [a-z -]+' $L/h0_f5n_features.log | tr '\n' ';' | cut -c1-170)); free $(freeg) GB"
  if CUDA_VISIBLE_DEVICES= nice -n 10 $PY -I $A/hz_f5n_smoke.py > $L/h0_f5n_smoke.log 2>&1 && grep -q "SMOKE PASS" $L/h0_f5n_smoke.log; then
    F5N=1; log "f5n smoke PASS ($(grep -E '^inputs' $L/h0_f5n_smoke.log | cut -c1-60))"
  else log "f5n smoke FAILED: $(tail -n 2 $L/h0_f5n_smoke.log | tr '\n' ' ' | cut -c1-170) -> GPU 1 will train hz_t952 (as is)"; fi
else log "f5n inputs FAILED: $(tail -n 2 $L/h0_f5n_features.log | tr '\n' ' ' | cut -c1-170) -> GPU 1 will train hz_t952 (as is)"; fi
until tail -n +$((MARK0 + 1)) $L/s19_markers.log | grep -Eq "^S78 [0-9]{2}:[0-9]{2} free .*ready for pull \(|^S78 DONE"; do
  [ "$(date +%s)" -ge "$END" ] && { log "STOP: s78 never finished"; fin; exit 1; }; sleep 60; done
until ! pgrep -f "[s]cripts/(train|rescore)_nn.py|[t]rain_nn_[a-z]*.py|[s]core_rulermask|[a-z]*_run.py" > /dev/null; do sleep 30; done
log "GPUs free; host-inputs check on val"
CUDA_VISIBLE_DEVICES=0 $PY $A/hv_hostcheck.py val > $L/h0_hostcheck.log 2>&1
grep -q "PASS" $L/h0_hostcheck.log || { log "STOP: host-inputs check: $(tail -n 2 $L/h0_hostcheck.log | tr '\n' ' ' | cut -c1-160)"; fin; exit 1; }
train_member() {  # GPU recipe seed member -> log runs/h0_<member without hz_>.log
  AVITO_HOST_INPUTS=1 CUDA_VISIBLE_DEVICES=$1 nice -n 0 $PY scripts/04_train_member.py configs/recipes/$2.toml \
    --seed $3 --member $4 --device cuda:0 > $L/h0_${4#hz_}.log 2>&1; }
if [ $F5N = 1 ]; then log "host-inputs check PASS; training hz_t951 (as is, GPU 0) and hz_t951f (+ our f5 dynamics, GPU 1)"
else log "host-inputs check PASS; training hz_t951 (GPU 0) and hz_t952 (GPU 1), both as is"; fi
train_member 0 teacher_hard_label_noenc 951 hz_t951 &
P0=$!
sleep 120
if [ $F5N = 1 ]; then
  t1=$(date +%s)
  train_member 1 teacher_hard_label_noenc_f5n 951 hz_t951f; rc=$?
  if [ $rc -ne 0 ] && [ $(( $(date +%s) - t1 )) -lt 3600 ]; then
    log "hz_t951f FAILED after $(( ($(date +%s) - t1) / 60 )) min (rc $rc): $(tail -n 2 $L/h0_t951f.log | tr '\n' ' ' | cut -c1-150) -> hz_t952 (as is) on GPU 1"
    train_member 1 teacher_hard_label_noenc 952 hz_t952
  fi
else
  train_member 1 teacher_hard_label_noenc 952 hz_t952
fi
wait $P0
for m in hz_t951 hz_t951f hz_t952; do
  [ -f $L/h0_${m#hz_}.log ] && log "$m: $(grep -i -E "holdout|best|val" $L/h0_${m#hz_}.log | tail -n 1 | cut -c1-150) | $(ls artifacts/runs/predictions/nn_${m}_trainonly_*.npy 2>/dev/null | wc -l) prediction files"
done
$PY -I - <<'PYEOF' > $L/h0_export.log 2>&1
import sys
sys.path.insert(0, "/workspace/hivaze")
import numpy as np, polars as pl
from pathlib import Path
from avito_ranker.data.flatten import read_feeds, read_flat
out = Path("/workspace/avito/runs/hz_stage0"); out.mkdir(exist_ok=True)
for split in ("val", "test"):
    feeds = read_feeds(split); sizes = feeds["M"].to_numpy()
    fid = np.repeat(feeds["feed_id"].to_numpy(), sizes); item = read_flat(split, "cand_item_id", mmap=False)
    for m in ("hz_t951", "hz_t951f", "hz_t952"):
        f = Path(f"/workspace/hivaze/artifacts/runs/predictions/nn_{m}_trainonly_{split}.npy")
        if f.exists():
            pl.DataFrame({"feed_id": fid.astype(np.int32), "item_id": np.asarray(item).astype(np.int32), "score": np.load(f).astype(np.float32)}).write_parquet(out / f"{m}_{split}.parquet")
            print(split, m, "written")
PYEOF
mkdir -p $L/hz_stage0
for f in h0_t951f.log h0_t952.log h0_f5n_features.log h0_f5n_smoke.log; do [ -f $L/$f ] && cp $L/$f $L/hz_stage0/; done
log "export: $(grep -c written $L/h0_export.log) parquet files ($(tail -n 1 $L/h0_export.log | cut -c1-100)); ready for pull (hz_stage0)"
t0=$(date +%s); until [ -f $L/H0_PULLED ]; do [ $(( $(date +%s) - t0 )) -ge 3600 ] && { log "no H0_PULLED within 60 min"; break; }; sleep 30; done
fin
