#!/bin/bash
# h0c (26.11 ~21:45 MSK): second seeds of the h0b pair, right after h0b (the GPUs would idle until
# the morning): hz_t952 = hivaze as is (GPU 0) and hz_t952f = hivaze + our 19 f5n inputs (GPU 1), seed 952 both. Gives the seed noise of
# the f5 / no-f5 comparison and two teachers per variant for stage 1.
# Guards: starts after h0b's pull point (or H0 DONE) and once no trainer is left; needs h0b's host-inputs check PASS; the f5n seed only if
# hz_t951f produced predictions (else GPU 1 trains one more as-is seed); never reuses a member name (checkpoint / predictions exist).
# Outputs runs/hz_stage0b/*.parquet (+ logs) -> local puller n136; markers "H0C".
cd /workspace/hivaze || exit 1
log() { echo "H0C $(date -u +%H:%M) $*" >> /workspace/avito/runs/s19_markers.log; }
fin() { echo "H0C DONE" >> /workspace/avito/runs/s19_markers.log; }
PY=/workspace/hivaze/.venv/bin/python; L=/workspace/avito/runs; R=artifacts/runs
export OMP_NUM_THREADS=12 NUMBA_NUM_THREADS=12 POLARS_MAX_THREADS=12 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
END=$(( $(date +%s) + 20 * 3600 )); MARK0=$(wc -l < $L/s19_markers.log)
log "armed (pid $$): second seeds hz_t952 (as is) / hz_t952f (+ our f5 dynamics) after h0b"
until tail -n +$((MARK0 + 1)) $L/s19_markers.log | grep -Eq "^H0 [0-9]{2}:[0-9]{2} export: .*ready for pull|^H0 DONE"; do
  [ "$(date +%s)" -ge "$END" ] && { log "STOP: h0b never finished"; fin; exit 1; }; sleep 60; done
until ! pgrep -f "[0]4_train_member.py|[s]cripts/(train|rescore)_nn.py|[t]rain_nn_[a-z]*.py|[a-z]*_run.py" > /dev/null; do sleep 30; done
grep -q "PASS" $L/h0_hostcheck.log 2>/dev/null || { log "STOP: h0b's host-inputs check did not pass"; fin; exit 1; }
taken() { [ -e $R/checkpoints/$1.pt ] || [ -e $R/predictions/nn_$1_trainonly_val.npy ] || [ -e $R/predictions/nn_$1_trainonly_test.npy ]; }
s=952; while taken hz_t$s; do s=$((s + 1)); done
M0=hz_t$s; C0=teacher_hard_label_noenc; S0=$s
if [ -e $R/predictions/nn_hz_t951f_trainonly_val.npy ] && ! taken hz_t952f; then
  M1=hz_t952f; C1=teacher_hard_label_noenc_f5n; S1=952
else
  s=$((S0 + 1)); while taken hz_t$s; do s=$((s + 1)); done
  M1=hz_t$s; C1=teacher_hard_label_noenc; S1=$s
fi
train_member() {  # GPU recipe seed member -> log runs/h0_<member without hz_>.log
  AVITO_HOST_INPUTS=1 CUDA_VISIBLE_DEVICES=$1 nice -n 0 $PY scripts/04_train_member.py configs/recipes/$2.toml \
    --seed $3 --member $4 --device cuda:0 > $L/h0_${4#hz_}.log 2>&1; }
log "training $M0 ($C0, GPU 0) and $M1 ($C1, GPU 1)"
train_member 0 $C0 $S0 $M0 &
P0=$!
sleep 120
train_member 1 $C1 $S1 $M1
wait $P0
for m in $M0 $M1; do
  log "$m: $(grep -i -E "holdout|best|val" $L/h0_${m#hz_}.log | tail -n 1 | cut -c1-150) | $(ls $R/predictions/nn_${m}_trainonly_*.npy 2>/dev/null | wc -l) prediction files"
done
MEMBERS="$M0 $M1" $PY -I - <<'PYEOF' > $L/h0c_export.log 2>&1
import os, sys
sys.path.insert(0, "/workspace/hivaze")
import numpy as np, polars as pl
from pathlib import Path
from avito_ranker.data.flatten import read_feeds, read_flat
out = Path("/workspace/avito/runs/hz_stage0b"); out.mkdir(exist_ok=True)
for split in ("val", "test"):
    feeds = read_feeds(split); sizes = feeds["M"].to_numpy()
    fid = np.repeat(feeds["feed_id"].to_numpy(), sizes); item = read_flat(split, "cand_item_id", mmap=False)
    for m in os.environ["MEMBERS"].split():
        f = Path(f"/workspace/hivaze/artifacts/runs/predictions/nn_{m}_trainonly_{split}.npy")
        if f.exists():
            pl.DataFrame({"feed_id": fid.astype(np.int32), "item_id": np.asarray(item).astype(np.int32), "score": np.load(f).astype(np.float32)}).write_parquet(out / f"{m}_{split}.parquet")
            print(split, m, "written")
PYEOF
mkdir -p $L/hz_stage0b
for m in $M0 $M1; do [ -f $L/h0_${m#hz_}.log ] && cp $L/h0_${m#hz_}.log $L/hz_stage0b/; done
log "export: $(grep -c written $L/h0c_export.log) parquet files ($(tail -n 1 $L/h0c_export.log | cut -c1-100)); ready for pull (hz_stage0b)"
t0=$(date +%s); until [ -f $L/H0C_PULLED ]; do [ $(( $(date +%s) - t0 )) -ge 3600 ] && { log "no H0C_PULLED within 60 min"; break; }; sleep 30; done
fin
