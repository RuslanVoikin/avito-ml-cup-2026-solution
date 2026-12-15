#!/bin/bash
# h6 (28.11 ~00:00 MSK; research_1123 «Дополнение 26», patches/model4): MODEL 4
# «голосование истории» = a new architecture with its own teachers and students inside the GitHub pipeline (its data, features incl. our
# f5n columns, trainer and distillation), after S83. Independence recipe of that session: own code / own teacher line -> corr 0.91-0.95.
# Steps:
#   1. install: train.py / checkpoint.py build the model through _arch_model (AVITO_ARCH=votes -> vote ranker; unset -> the package's
#      Ranker, nothing changes for other jobs) + recipes teacher_hz_vote / student_wide_noenc_f5n_hzvote + paths entry hz_vote;
#   2. GPU smoke: a 0.02-epoch (≈ 200-step) model-4 student on the existing f5n teacher into a side folder must finish with val + test
#      predictions (memory / NaN / save / predict on the GPU and the host-inputs loader);
#   3. two model-4 teachers hz_v951 / hz_v952 (teacher_hard_label_noenc_f5n: width 128, 10 epochs, hard labels), GPU 0 / GPU 1;
#   4. gate on val (hz_pool_gate.py): STOP if their pool is > 0.0032 below the GitHub f5n teachers' pool (hz_t951f / hz_t952f); the
#      within-feed corr with that pool says whether it is a new line (<= 0.96) or a brother of their family (> 0.97);
#   5. dump + average -> teacher hz_vote; two model-4 students hz_sv961 / hz_sv962 (width 192, f5n view, teacher weight 0.5);
#   6. export val / test parquets of all model-4 members -> runs/hz_h6 -> local puller n145.
# Read (morning, local): pair level (README bar >= 0.3980 on their val), corr with the GitHub group and our side, then the 4-family mix
# weight from val only (no fitting on Public). Cost ≈ 4.5 h on both GPUs ≈ $5.5. Markers "H6".
cd /workspace/hivaze || exit 1
W=H6; w=h6
log() { echo "$W $(date -u +%H:%M) $*" >> /workspace/avito/runs/s19_markers.log; }
fin() { echo "$W DONE" >> /workspace/avito/runs/s19_markers.log; }
PY=/workspace/hivaze/.venv/bin/python; L=/workspace/avito/runs; R=artifacts/runs; RC=configs/recipes; M4=/workspace/agents/main/model4
export OMP_NUM_THREADS=12 NUMBA_NUM_THREADS=12 POLARS_MAX_THREADS=12 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
AFTER=${AFTER:-S83}; END=$(( $(date +%s) + 14 * 3600 )); MARK0=$(wc -l < $L/s19_markers.log)
log "armed (pid $$): model 4 (history voting): install -> smoke -> teachers hz_v951 / hz_v952 -> gate -> students hz_sv961 / hz_sv962, after $AFTER"
until tail -n +$((MARK0 + 1)) $L/s19_markers.log | grep -Eq "^$AFTER [0-9]{2}:[0-9]{2} (export: |free ).*ready for pull|^$AFTER DONE"; do
  [ "$(date +%s)" -ge "$END" ] && { log "STOP: $AFTER never finished"; fin; exit 1; }; sleep 60; done
until ! pgrep -f "[0]4_train_member.py|[0]5_build_teacher.py|[s]cripts/(train|rescore)_nn.py|[t]rain_nn_[a-z]*.py|[s]core_rulermask|[a-z]*_run.py" > /dev/null; do sleep 30; done
log "GPUs free"
[ "$(md5sum < $M4/vote_ranker.py | cut -c1-8)" = 87feed60 ] || { log "STOP: vote_ranker.py md5"; fin; exit 1; }
[ "$(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9)" -ge 8 ] || { log "STOP: < 8 GB free"; fin; exit 1; }
$PY -I $M4/install_model4.py > $L/h6_install.log 2>&1 && grep -q "INSTALL OK" $L/h6_install.log \
  || { log "STOP: install failed: $(tail -n 2 $L/h6_install.log | tr '\n' ' ' | cut -c1-180)"; fin; exit 1; }
log "install: $(grep -E '^check|patched|already|skipped' $L/h6_install.log | tr '\n' ' ' | cut -c1-230)"
taken() { [ -e $R/checkpoints/$1.pt ] || [ -e $R/predictions/nn_$1_trainonly_val.npy ] || [ -e $R/predictions/nn_$1_trainonly_test.npy ]; }
for m in hz_v951 hz_v952 hz_sv961 hz_sv962; do taken $m && { log "STOP: member $m exists"; fin; exit 1; }; done
train_member() {  # GPU recipe seed member [extra args] -> log runs/h6_<member without hz_>.log; model 4 via AVITO_ARCH=votes
  env AVITO_ARCH=votes PYTHONPATH=$M4 AVITO_HOST_INPUTS=1 CUDA_VISIBLE_DEVICES=$1 nice -n 0 $PY scripts/04_train_member.py \
    configs/recipes/$2.toml --seed $3 --member $4 --device cuda:0 $5 > $L/${w}_${4#hz_}.log 2>&1; }
# ---- 2. GPU smoke
rm -rf $M4/smoke_out
( nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -l 5 > $L/h6_smoke.mem ) & MON=$!
timeout 1500 env AVITO_ARCH=votes PYTHONPATH=$M4 AVITO_HOST_INPUTS=1 CUDA_VISIBLE_DEVICES=0 $PY scripts/04_train_member.py \
  configs/recipes/student_wide_noenc_f5n_hzf5n.toml --seed 961 --member hz_vsmoke --device cuda:0 --epochs 0.02 --out-dir $M4/smoke_out \
  > $L/h6_vsmoke.log 2>&1
rc=$?; kill $MON 2>/dev/null
peak=$(awk -F', ' '$1 == 0 {print $2}' $L/h6_smoke.mem | sort -n | tail -1)
if [ -s "$M4/smoke_out/predictions/nn_hz_vsmoke_trainonly_val.npy" ] && [ -s "$M4/smoke_out/predictions/nn_hz_vsmoke_trainonly_test.npy" ]; then
  log "smoke PASS (exit $rc, peak GPU0 ${peak:-?} MiB): $(grep -i -E 'val|ndcg' $L/h6_vsmoke.log | tail -n 1 | cut -c1-120)"
else
  log "STOP: smoke failed (exit $rc, peak ${peak:-?} MiB): $(grep -m1 -E 'Error|error|nan' $L/h6_vsmoke.log | cut -c1-160)"; fin; exit 1
fi
rm -rf $M4/smoke_out
# ---- 3. teachers
log "teachers hz_v951 (GPU 0) and hz_v952 (GPU 1), recipe teacher_hard_label_noenc_f5n, model 4"
train_member 0 teacher_hard_label_noenc_f5n 951 hz_v951 &
P0=$!
sleep 120
train_member 1 teacher_hard_label_noenc_f5n 952 hz_v952
wait $P0
for m in hz_v951 hz_v952; do
  log "$m: $(grep -i -E 'val|ndcg' $L/${w}_${m#hz_}.log | tail -n 1 | cut -c1-150) | $(ls $R/predictions/nn_${m}_trainonly_*.npy 2>/dev/null | wc -l) prediction files"
done
EXPORT="hz_v951 hz_v952"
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
  cp $L/h6_gate.log $L/h6_install.log $L/hz_$w/ 2>/dev/null
  log "export: $(grep -c written $L/${w}_export.log) parquet files ($(tail -n 1 $L/${w}_export.log | cut -c1-100)); ready for pull (hz_$w)"
  t0=$(date +%s); until [ -f $L/${W}_PULLED ]; do [ $(( $(date +%s) - t0 )) -ge 3600 ] && { log "no ${W}_PULLED within 60 min"; break; }; sleep 30; done
  fin; exit 0; }
for m in hz_v951 hz_v952; do [ -s $R/predictions/nn_${m}_trainonly_val.npy ] || { log "STOP: teacher $m has no val predictions"; finish; }; done
# ---- 4. gate
$PY -I $M4/hz_pool_gate.py hz_v951,hz_v952 hz_t951f,hz_t952f > $L/h6_gate.log 2>&1
log "gate: $(grep -E '^pool|^within' $L/h6_gate.log | tr '\n' ' ' | cut -c1-260)"
grep -q "^GATE GO" $L/h6_gate.log || { log "$(grep -E '^GATE' $L/h6_gate.log | cut -c1-200) -> no students (teachers exported)"; finish; }
log "$(grep -E '^GATE' $L/h6_gate.log | cut -c1-200)"
# ---- 5. teacher file + students
env AVITO_ARCH=votes PYTHONPATH=$M4 AVITO_HOST_INPUTS=1 CUDA_VISIBLE_DEVICES=0 $PY scripts/05_build_teacher.py dump \
  $R/checkpoints/hz_v951.pt $R/checkpoints/hz_v952.pt --out-file artifacts/teachers/teacher_hzV.npy --device cuda:0 > $L/h6_dump.log 2>&1 \
  || { log "STOP: dump failed: $(tail -n 2 $L/h6_dump.log | tr '\n' ' ' | cut -c1-160)"; finish; }
$PY scripts/05_build_teacher.py average configs/recipes/teacher_hz_vote.toml > $L/h6_avg.log 2>&1 \
  || { log "STOP: average failed: $(tail -n 1 $L/h6_avg.log | cut -c1-160)"; finish; }
[ -s artifacts/teachers/teacher_hz_vote.npy ] || { log "STOP: no teacher_hz_vote.npy"; finish; }
log "teacher hz_vote built ($(tail -n 1 $L/h6_avg.log | cut -c1-120)); students hz_sv961 (GPU 0) and hz_sv962 (GPU 1)"
train_member 0 student_wide_noenc_f5n_hzvote 961 hz_sv961 &
P0=$!
sleep 120
train_member 1 student_wide_noenc_f5n_hzvote 962 hz_sv962
wait $P0
for m in hz_sv961 hz_sv962; do
  log "$m: $(grep -i -E 'val|ndcg' $L/${w}_${m#hz_}.log | tail -n 1 | cut -c1-150) | $(ls $R/predictions/nn_${m}_trainonly_*.npy 2>/dev/null | wc -l) prediction files"
done
EXPORT="hz_v951 hz_v952 hz_sv961 hz_sv962"
finish
