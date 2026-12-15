#!/bin/bash
# h8b (29.11 ~15:10 MSK; option 2: model 4b only, skip the 4c pair to fit the credit): continuation of H8 after its
# 4b teacher pair. H8's bash (pid 317) is stopped before it starts the 4c teachers; the running 4b teachers (hz_vb951 / hz_vb952,
# half-batch recipe) keep going. Then: gate (hz_pool_gate2.py: pool within 0.0015 of the GitHub f5n teachers, corr <= 0.96) ->
# if GO: dump + average teacher hz_vote4b, two 4b students hz_sb961 / hz_sb962 (half batch) -> export to runs/hz_h8 (markers "H8", so
# the puller n148 works unchanged; flag runs/H8_PULLED).
cd /workspace/hivaze || exit 1
W=H8; w=h8
log() { echo "$W $(date -u +%H:%M) $*" >> /workspace/avito/runs/s19_markers.log; }
fin() { echo "$W DONE" >> /workspace/avito/runs/s19_markers.log; }
PY=/workspace/hivaze/.venv/bin/python; L=/workspace/avito/runs; R=artifacts/runs; M4=/workspace/agents/main/model4
export OMP_NUM_THREADS=12 NUMBA_NUM_THREADS=12 POLARS_MAX_THREADS=12 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
log "h8b armed (pid $$): 4b only (4c skipped): waits for the 4b teachers, gate, 4b students"
END=$(( $(date +%s) + 8 * 3600 ))
until [ -s $R/predictions/nn_hz_vb951_trainonly_test.npy ] && [ -s $R/predictions/nn_hz_vb952_trainonly_test.npy ] && ! pgrep -f "[0]4_train_member.py" > /dev/null; do
  [ "$(date +%s)" -ge "$END" ] && { log "STOP: 4b teachers never finished"; fin; exit 1; }; sleep 60; done
for m in hz_vb951 hz_vb952; do
  log "$m: $(grep -i -E 'val|ndcg' $L/${w}_${m#hz_}.log | tail -n 1 | cut -c1-150) | $(ls $R/predictions/nn_${m}_trainonly_*.npy 2>/dev/null | wc -l) prediction files"
done
EXPORT="hz_vb951 hz_vb952"
export_members() {
  MEMBERS="$1" OUT="/workspace/avito/runs/hz_$w" $PY -I - <<'PYEOF' >> $L/${w}_export.log 2>&1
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
}
finish() { export_members "$EXPORT"; mkdir -p $L/hz_$w
  for m in $EXPORT; do [ -f $L/${w}_${m#hz_}.log ] && cp $L/${w}_${m#hz_}.log $L/hz_$w/; done
  cp $L/h8_gate_*.log $L/h8_install.log $L/hz_$w/ 2>/dev/null
  log "export: $(grep -c written $L/${w}_export.log) parquet files ($(tail -n 1 $L/${w}_export.log | cut -c1-100)); ready for pull (hz_$w)"
  t0=$(date +%s); until [ -f $L/${W}_PULLED ]; do [ $(( $(date +%s) - t0 )) -ge 3600 ] && { log "no ${W}_PULLED within 60 min"; break; }; sleep 30; done
  fin; exit 0; }
$PY -I $M4/hz_pool_gate2.py hz_vb951,hz_vb952 hz_t951f,hz_t952f 0.0015 0.96 > $L/h8_gate_4b.log 2>&1
log "gate 4b: $(grep -E '^pool|^GATE' $L/h8_gate_4b.log | tr '\n' ' ' | cut -c1-260)"
grep -q "^GATE GO" $L/h8_gate_4b.log || { log "4b did not pass the gate -> no students (teachers exported)"; finish; }
env AVITO_ARCH=votes AVITO_VOTES=4b PYTHONPATH=$M4 AVITO_HOST_INPUTS=1 CUDA_VISIBLE_DEVICES=0 $PY scripts/05_build_teacher.py dump \
  $R/checkpoints/hz_vb951.pt $R/checkpoints/hz_vb952.pt --out-file artifacts/teachers/teacher_hzV4b.npy --device cuda:0 > $L/h8_dump.log 2>&1 \
  || { log "STOP: dump failed: $(tail -n 2 $L/h8_dump.log | tr '\n' ' ' | cut -c1-160)"; finish; }
$PY scripts/05_build_teacher.py average configs/recipes/teacher_hz_vote4b.toml > $L/h8_avg.log 2>&1 \
  || { log "STOP: average failed: $(tail -n 1 $L/h8_avg.log | cut -c1-160)"; finish; }
[ -s artifacts/teachers/teacher_hz_vote4b.npy ] || { log "STOP: no teacher_hz_vote4b.npy"; finish; }
log "teacher hz_vote4b built ($(tail -n 1 $L/h8_avg.log | cut -c1-120)); students hz_sb961 (GPU 0) and hz_sb962 (GPU 1), half batch"
train_member() {  # GPU recipe seed member
  env AVITO_ARCH=votes AVITO_VOTES=4b PYTHONPATH=$M4 AVITO_HOST_INPUTS=1 CUDA_VISIBLE_DEVICES=$1 nice -n 0 $PY scripts/04_train_member.py \
    configs/recipes/$2.toml --seed $3 --member $4 --device cuda:0 > $L/${w}_${4#hz_}.log 2>&1; }
train_member 0 student_wide_noenc_f5n_hzvote4b_hb 961 hz_sb961 &
P0=$!
sleep 120
train_member 1 student_wide_noenc_f5n_hzvote4b_hb 962 hz_sb962
wait $P0
for m in hz_sb961 hz_sb962; do
  log "$m: $(grep -i -E 'val|ndcg' $L/${w}_${m#hz_}.log | tail -n 1 | cut -c1-150) | $(ls $R/predictions/nn_${m}_trainonly_*.npy 2>/dev/null | wc -l) prediction files"
done
EXPORT="$EXPORT hz_sb961 hz_sb962"
finish
