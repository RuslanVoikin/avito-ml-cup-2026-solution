#!/bin/bash
# hwave (26.11 ~23:00 MSK): one more wave of hivaze
# students after the previous wave, so the box stays busy until the morning decision (cancel by PID if a variant is dropped).
# Env: W = this wave's marker (H3, H4), AFTER = the previous wave's marker (H2, H3), KIND = s (full student_wide_noenc) or
# p (popularity_light_noenc), SEED = base seed. Pair: as is on GPU 0 + f5n on GPU 1 (if the f5n teacher file exists, else one more
# as-is seed). Never reuses a member name. Outputs runs/hz_<w>/*.parquet (+ logs) -> local puller; markers "<W>".
cd /workspace/hivaze || exit 1
W=${W:?}; AFTER=${AFTER:?}; KIND=${KIND:?}; SEED=${SEED:?}; w=$(echo "$W" | tr 'A-Z' 'a-z')
log() { echo "$W $(date -u +%H:%M) $*" >> /workspace/avito/runs/s19_markers.log; }
fin() { echo "$W DONE" >> /workspace/avito/runs/s19_markers.log; }
PY=/workspace/hivaze/.venv/bin/python; L=/workspace/avito/runs; R=artifacts/runs; RC=configs/recipes
export OMP_NUM_THREADS=12 NUMBA_NUM_THREADS=12 POLARS_MAX_THREADS=12 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
case $KIND in
  s) CA=student_wide_noenc_hzasis; CF=student_wide_noenc_f5n_hzf5n ;;
  p) CA=student_popularity_light_noenc_hzasis; CF=student_popularity_light_noenc_f5n_hzf5n ;;
  *) echo "KIND must be s or p"; exit 1 ;;
esac
END=$(( $(date +%s) + 30 * 3600 )); MARK0=$(wc -l < $L/s19_markers.log)
log "armed (pid $$): wave of $( [ $KIND = s ] && echo full || echo popularity-light) students (seed $SEED, as is + f5n) after $AFTER"
until tail -n +$((MARK0 + 1)) $L/s19_markers.log | grep -Eq "^$AFTER [0-9]{2}:[0-9]{2} export: .*ready for pull|^$AFTER DONE"; do
  [ "$(date +%s)" -ge "$END" ] && { log "STOP: $AFTER never finished"; fin; exit 1; }; sleep 60; done
until ! pgrep -f "[0]4_train_member.py|[0]5_build_teacher.py|[s]cripts/(train|rescore)_nn.py|[t]rain_nn_[a-z]*.py|[a-z]*_run.py" > /dev/null; do sleep 30; done
[ -e artifacts/teachers/teacher_hz_asis.npy ] || { log "STOP: no as-is teacher file"; fin; exit 1; }
for f in $CA $CF; do [ -e $RC/$f.toml ] || { log "STOP: recipe $f.toml missing"; fin; exit 1; }; done
taken() { [ -e $R/checkpoints/$1.pt ] || [ -e $R/predictions/nn_$1_trainonly_val.npy ] || [ -e $R/predictions/nn_$1_trainonly_test.npy ]; }
s=$SEED; while taken hz_$KIND$s; do s=$((s + 1)); done; M0=hz_$KIND$s; S0=$s
if [ -e artifacts/teachers/teacher_hz_f5n.npy ] && ! taken hz_$KIND${SEED}f; then M1=hz_$KIND${SEED}f; C1=$CF; S1=$SEED
else s=$((S0 + 1)); while taken hz_$KIND$s; do s=$((s + 1)); done; M1=hz_$KIND$s; C1=$CA; S1=$s; fi
train_member() {  # GPU recipe seed member -> log runs/<w>_<member without hz_>.log
  AVITO_HOST_INPUTS=1 CUDA_VISIBLE_DEVICES=$1 nice -n 0 $PY scripts/04_train_member.py configs/recipes/$2.toml \
    --seed $3 --member $4 --device cuda:0 > $L/${w}_${4#hz_}.log 2>&1; }
log "training $M0 ($CA, GPU 0) and $M1 ($C1, GPU 1)"
train_member 0 $CA $S0 $M0 &
P0=$!
sleep 120
train_member 1 $C1 $S1 $M1
wait $P0
for m in $M0 $M1; do
  log "$m: $(grep -i -E "val|ndcg" $L/${w}_${m#hz_}.log | tail -n 1 | cut -c1-150) | $(ls $R/predictions/nn_${m}_trainonly_*.npy 2>/dev/null | wc -l) prediction files"
done
MEMBERS="$M0 $M1" OUT="/workspace/avito/runs/hz_$w" $PY -I - <<'PYEOF' > $L/${w}_export.log 2>&1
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
for m in $M0 $M1; do [ -f $L/${w}_${m#hz_}.log ] && cp $L/${w}_${m#hz_}.log $L/hz_$w/; done
log "export: $(grep -c written $L/${w}_export.log) parquet files ($(tail -n 1 $L/${w}_export.log | cut -c1-100)); ready for pull (hz_$w)"
t0=$(date +%s); until [ -f $L/${W}_PULLED ]; do [ $(( $(date +%s) - t0 )) -ge 3600 ] && { log "no ${W}_PULLED within 60 min"; break; }; sleep 30; done
fin
