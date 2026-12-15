#!/bin/bash
# h5 (27.11 ~17:15 MSK; research_1123 «Дополнение 22»): a new hivaze student generation
# with the MIXED teacher hz_mix = 50 / 50 of the hivaze f5n teacher and our teacher16 on the train rows (jobs/box/hivaze/hz_mix_teacher.py:
# teachers only, our side scaled to the hivaze teacher's RMS, the mix scaled back -> same target sharpness), after S82.
# Members: hz_s961m (seed 961, GPU 0) and hz_s962m (seed 962, GPU 1) with recipe student_wide_noenc_f5n_hzmix = the recipe of the current
# hz_s961f / hz_s962f (same seeds) with only the teacher changed -> paired reads against them.
# Read (local, morning): val level vs s961f / s962f (paired); the group in the mix with our record vs the current group; test correlation
# with 136 / 137 -> round-14 public forecast at κ 0.12 (val under-reads the diversity cost: κ on val ≈ 0.08). Adopt only if that forecast
# beats the current group. Cost ≈ 2-2.5 h on both GPUs ≈ $3. Outputs runs/hz_h5/*.parquet -> local puller n143; markers "H5".
cd /workspace/hivaze || exit 1
W=H5; w=h5
log() { echo "$W $(date -u +%H:%M) $*" >> /workspace/avito/runs/s19_markers.log; }
fin() { echo "$W DONE" >> /workspace/avito/runs/s19_markers.log; }
PY=/workspace/hivaze/.venv/bin/python; L=/workspace/avito/runs; R=artifacts/runs; RC=configs/recipes
export OMP_NUM_THREADS=12 NUMBA_NUM_THREADS=12 POLARS_MAX_THREADS=12 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
AFTER=${AFTER:-S82}; END=$(( $(date +%s) + 12 * 3600 )); MARK0=$(wc -l < $L/s19_markers.log)
log "armed (pid $$): mixed-teacher hivaze students hz_s961m / hz_s962m (teacher hz_mix) after $AFTER"
until tail -n +$((MARK0 + 1)) $L/s19_markers.log | grep -Eq "^$AFTER [0-9]{2}:[0-9]{2} (export: |free ).*ready for pull|^$AFTER DONE"; do
  [ "$(date +%s)" -ge "$END" ] && { log "STOP: $AFTER never finished"; fin; exit 1; }; sleep 60; done
until ! pgrep -f "[0]4_train_member.py|[0]5_build_teacher.py|[s]cripts/(train|rescore)_nn.py|[t]rain_nn_[a-z]*.py|[s]core_rulermask|[a-z]*_run.py" > /dev/null; do sleep 30; done
log "GPUs free"
[ -s artifacts/teachers/teacher_hz_mix.npy ] || { log "STOP: no mixed teacher file"; fin; exit 1; }
[ -e $RC/student_wide_noenc_f5n_hzmix.toml ] || { log "STOP: recipe student_wide_noenc_f5n_hzmix.toml missing"; fin; exit 1; }
grep -q '^hz_mix = ' configs/paths.toml || { log "STOP: no hz_mix entry in configs/paths.toml"; fin; exit 1; }
grep -q '^teacher = "hz_mix"' $RC/student_wide_noenc_f5n_hzmix.toml || { log "STOP: recipe does not name hz_mix"; fin; exit 1; }
taken() { [ -e $R/checkpoints/$1.pt ] || [ -e $R/predictions/nn_$1_trainonly_val.npy ] || [ -e $R/predictions/nn_$1_trainonly_test.npy ]; }
for m in hz_s961m hz_s962m; do taken $m && { log "STOP: member $m exists"; fin; exit 1; }; done
train_member() {  # GPU recipe seed member -> log runs/<w>_<member without hz_>.log
  AVITO_HOST_INPUTS=1 CUDA_VISIBLE_DEVICES=$1 nice -n 0 $PY scripts/04_train_member.py configs/recipes/$2.toml \
    --seed $3 --member $4 --device cuda:0 > $L/${w}_${4#hz_}.log 2>&1; }
M0=hz_s961m; M1=hz_s962m
log "training $M0 (seed 961, GPU 0) and $M1 (seed 962, GPU 1), recipe student_wide_noenc_f5n_hzmix"
train_member 0 student_wide_noenc_f5n_hzmix 961 $M0 &
P0=$!
sleep 120
train_member 1 student_wide_noenc_f5n_hzmix 962 $M1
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
