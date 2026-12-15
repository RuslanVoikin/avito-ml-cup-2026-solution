#!/bin/bash
# h2 (26.11 ~22:55 MSK): wave 2 of hivaze stage 1 right after h1, so the box keeps its GPUs busy
# until the morning decision (a stopped box can lose them). One popularity-light student per variant (8 popularity inputs out, one
# clipped exposure count in: the authors' insurance against the staler private): hz_p961 = as is (teacher hz_asis, GPU 0), hz_p961f =
# + our f5n inputs (teacher hz_f5n, GPU 1). Without the f5n teacher file GPU 1 trains a second as-is one. Never reuses a member name.
# Recipes: /workspace/agents/main/hivaze/hz_stage1b_setup.py (already written). Outputs runs/hz_stage1b -> local puller n138; markers "H2".
cd /workspace/hivaze || exit 1
log() { echo "H2 $(date -u +%H:%M) $*" >> /workspace/avito/runs/s19_markers.log; }
fin() { echo "H2 DONE" >> /workspace/avito/runs/s19_markers.log; }
PY=/workspace/hivaze/.venv/bin/python; L=/workspace/avito/runs; R=artifacts/runs; RC=configs/recipes
export OMP_NUM_THREADS=12 NUMBA_NUM_THREADS=12 POLARS_MAX_THREADS=12 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
END=$(( $(date +%s) + 24 * 3600 )); MARK0=$(wc -l < $L/s19_markers.log)
log "armed (pid $$): popularity-light students hz_p961 (as is) / hz_p961f (+ our f5 dynamics) after h1"
until tail -n +$((MARK0 + 1)) $L/s19_markers.log | grep -Eq "^H1 [0-9]{2}:[0-9]{2} export: .*ready for pull|^H1 DONE"; do
  [ "$(date +%s)" -ge "$END" ] && { log "STOP: h1 never finished"; fin; exit 1; }; sleep 60; done
until ! pgrep -f "[0]4_train_member.py|[0]5_build_teacher.py|[s]cripts/(train|rescore)_nn.py|[t]rain_nn_[a-z]*.py|[a-z]*_run.py" > /dev/null; do sleep 30; done
[ -e artifacts/teachers/teacher_hz_asis.npy ] || { log "STOP: no as-is teacher file (h1 did not build it)"; fin; exit 1; }
for f in student_popularity_light_noenc_hzasis student_popularity_light_noenc_f5n_hzf5n; do
  [ -e $RC/$f.toml ] || { log "STOP: recipe $f.toml missing"; fin; exit 1; }; done
taken() { [ -e $R/checkpoints/$1.pt ] || [ -e $R/predictions/nn_$1_trainonly_val.npy ] || [ -e $R/predictions/nn_$1_trainonly_test.npy ]; }
s=961; while taken hz_p$s; do s=$((s + 1)); done; M0=hz_p$s; S0=$s
if [ -e artifacts/teachers/teacher_hz_f5n.npy ] && ! taken hz_p961f; then M1=hz_p961f; C1=student_popularity_light_noenc_f5n_hzf5n; S1=961
else s=$((S0 + 1)); while taken hz_p$s; do s=$((s + 1)); done; M1=hz_p$s; C1=student_popularity_light_noenc_hzasis; S1=$s; fi
train_member() {  # GPU recipe seed member -> log runs/h2_<member without hz_>.log
  AVITO_HOST_INPUTS=1 CUDA_VISIBLE_DEVICES=$1 nice -n 0 $PY scripts/04_train_member.py configs/recipes/$2.toml \
    --seed $3 --member $4 --device cuda:0 > $L/h2_${4#hz_}.log 2>&1; }
log "training $M0 (student_popularity_light_noenc_hzasis, GPU 0) and $M1 ($C1, GPU 1)"
train_member 0 student_popularity_light_noenc_hzasis $S0 $M0 &
P0=$!
sleep 120
train_member 1 $C1 $S1 $M1
wait $P0
for m in $M0 $M1; do
  log "$m: $(grep -i -E "val|ndcg" $L/h2_${m#hz_}.log | tail -n 1 | cut -c1-150) | $(ls $R/predictions/nn_${m}_trainonly_*.npy 2>/dev/null | wc -l) prediction files"
done
MEMBERS="$M0 $M1" $PY -I - <<'PYEOF' > $L/h2_export.log 2>&1
import os, sys
sys.path.insert(0, "/workspace/hivaze")
import numpy as np, polars as pl
from pathlib import Path
from avito_ranker.data.flatten import read_feeds, read_flat
out = Path("/workspace/avito/runs/hz_stage1b"); out.mkdir(exist_ok=True)
for split in ("val", "test"):
    feeds = read_feeds(split); sizes = feeds["M"].to_numpy()
    fid = np.repeat(feeds["feed_id"].to_numpy(), sizes); item = read_flat(split, "cand_item_id", mmap=False)
    for m in os.environ["MEMBERS"].split():
        f = Path(f"/workspace/hivaze/artifacts/runs/predictions/nn_{m}_trainonly_{split}.npy")
        if f.exists():
            pl.DataFrame({"feed_id": fid.astype(np.int32), "item_id": np.asarray(item).astype(np.int32), "score": np.load(f).astype(np.float32)}).write_parquet(out / f"{m}_{split}.parquet")
            print(split, m, "written")
PYEOF
mkdir -p $L/hz_stage1b
for m in $M0 $M1; do [ -f $L/h2_${m#hz_}.log ] && cp $L/h2_${m#hz_}.log $L/hz_stage1b/; done
log "export: $(grep -c written $L/h2_export.log) parquet files ($(tail -n 1 $L/h2_export.log | cut -c1-100)); ready for pull (hz_stage1b)"
t0=$(date +%s); until [ -f $L/H2_PULLED ]; do [ $(( $(date +%s) - t0 )) -ge 3600 ] && { log "no H2_PULLED within 60 min"; break; }; sleep 30; done
fin
