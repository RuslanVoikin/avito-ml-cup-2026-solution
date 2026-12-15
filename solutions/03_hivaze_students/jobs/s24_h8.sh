#!/bin/bash
# h8 (research_1123 draft of 28.11 ~12:20 MSK, adopted by the 28.11 ~12:45 MSK; re-run 29.11 on the restarted old box with
# half batches (both smokes OOMed on 24 GB) and AFTER=none;
# REPORT «Дополнение 30–31», patches/model4/README.md). Runs after S84. Draft written locally from
# the main line's jobs/s24_h6.sh; puller n148 -> runs/hz_h8.
# MODEL 4b / 4c = model 4 («голосование истории») + every candidate's own reading of the events (4b) + attention among candidates (4c).
# Why: model 4 is independent (test corr with our side 0.898) but 0.0043 below the GitHub f5n students; 90 % of that gap sits in feeds
# whose contact wins no vote of the 20 newest events (p58_model4_loss_anatomy.log).
# Steps:
#   1. install_model4bc.py: file md5s, recipes of the two teacher lines and their students (no new patch of the package: the helper of
#      27.11 builds VoteRanker for AVITO_ARCH=votes, the variant comes from AVITO_VOTES=4b / 4c);
#   2. GPU smoke per variant (0.02-epoch student on the existing f5n teacher): memory / NaN / save / predict; a variant that fails is dropped;
#   3. teachers, recipe teacher_hard_label_noenc_f5n: 4b hz_vb951 / hz_vb952, then 4c hz_vc951 / hz_vc952 (GPU 0 / GPU 1 per pair);
#   4. gates on val (hz_pool_gate2.py) against the GitHub f5n teachers hz_t951f / hz_t952f: pool within 0.0015 (model 4: -0.0031) and
#      within-feed corr <= 0.96;
#   5. students for ONE variant: 4b if it passed, else 4c if it passed, else none; teacher dump + average, two students width 192;
#   6. export val / test parquets of every new member -> runs/hz_h8.
# Read (local): student pair vs the GitHub f5n pair (bar: gap <= 0.002 on val), test corr with our side / the label nets / hz8w / the final mix.
# Cost: 4 teachers + 2 students ≈ 4.5 + 4 GPU-h ≈ $10 (teachers only ≈ $5.5).  Markers "H8".
cd /workspace/hivaze || exit 1
W=H8; w=h8
log() { echo "$W $(date -u +%H:%M) $*" >> /workspace/avito/runs/s19_markers.log; }
fin() { echo "$W DONE" >> /workspace/avito/runs/s19_markers.log; }
PY=/workspace/hivaze/.venv/bin/python; L=/workspace/avito/runs; R=artifacts/runs; M4=/workspace/agents/main/model4
export OMP_NUM_THREADS=12 NUMBA_NUM_THREADS=12 POLARS_MAX_THREADS=12 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
AFTER=${AFTER:-S84}; END=$(( $(date +%s) + 20 * 3600 )); MARK0=$(wc -l < $L/s19_markers.log)
log "armed (pid $$): model 4b / 4c: install -> smoke -> teachers (4b pair, 4c pair) -> gates -> students of one variant, after $AFTER"
if [ "$AFTER" != none ]; then
until tail -n +$((MARK0 + 1)) $L/s19_markers.log | grep -Eq "^$AFTER [0-9]{2}:[0-9]{2} (export: |free ).*ready for pull|^$AFTER DONE"; do
  [ "$(date +%s)" -ge "$END" ] && { log "STOP: $AFTER never finished"; fin; exit 1; }; sleep 60; done
fi
until ! pgrep -f "[0]4_train_member.py|[0]5_build_teacher.py|[s]cripts/(train|rescore)_nn.py|[t]rain_nn_[a-z]*.py|[s]core_rulermask|[a-z]*_run.py" > /dev/null; do sleep 30; done
log "GPUs free"
[ "$(md5sum < $M4/vote_ranker.py | cut -c1-8)" = 03292c03 ] || { log "STOP: vote_ranker.py md5"; fin; exit 1; }
[ "$(md5sum < $M4/vote_ranker_glue.py | cut -c1-8)" = c355759b ] || { log "STOP: vote_ranker_glue.py md5"; fin; exit 1; }
[ "$(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9)" -ge 10 ] || { log "STOP: < 10 GB free"; fin; exit 1; }
$PY -I $M4/install_model4bc.py > $L/h8_install.log 2>&1 && grep -q "INSTALL 4BC OK" $L/h8_install.log \
  || { log "STOP: install failed: $(tail -n 2 $L/h8_install.log | tr '\n' ' ' | cut -c1-180)"; fin; exit 1; }
log "install: $(grep -E '^check|^files|^recipes|paths' $L/h8_install.log | tr '\n' ' ' | cut -c1-230)"
for f in teacher_hard_label_noenc_f5n student_wide_noenc_f5n_hzf5n student_wide_noenc_f5n_hzvote4b student_wide_noenc_f5n_hzvote4c; do
  sed -e 's/^max_candidates = 32768/max_candidates = 16384/' -e 's/^max_feeds = 512/max_feeds = 256/' configs/recipes/$f.toml > configs/recipes/${f}_hb.toml
  grep -q '^max_candidates = 16384' configs/recipes/${f}_hb.toml || { log "STOP: half-batch recipe $f failed"; fin; exit 1; }
done
log "half-batch recipes written (max_candidates 16384, max_feeds 256): 28.11 smokes OOMed on 24 GB at 32768"
taken() { [ -e $R/checkpoints/$1.pt ] || [ -e $R/predictions/nn_$1_trainonly_val.npy ] || [ -e $R/predictions/nn_$1_trainonly_test.npy ]; }
for m in hz_vb951 hz_vb952 hz_vc951 hz_vc952 hz_sb961 hz_sb962 hz_sc961 hz_sc962; do taken $m && { log "STOP: member $m exists"; fin; exit 1; }; done
train_member() {  # GPU variant recipe seed member [extra args] -> log runs/h8_<member without hz_>.log
  env AVITO_ARCH=votes AVITO_VOTES=$2 PYTHONPATH=$M4 AVITO_HOST_INPUTS=1 CUDA_VISIBLE_DEVICES=$1 nice -n 0 $PY scripts/04_train_member.py \
    configs/recipes/$3.toml --seed $4 --member $5 --device cuda:0 $6 > $L/${w}_${5#hz_}.log 2>&1; }
# ---- 2. GPU smoke per variant (4c first: it has the largest tensors)
smoke() {  # variant -> 0 when the 0.02-epoch run wrote val + test predictions
  rm -rf $M4/smoke_out
  ( nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -l 5 > $L/h8_smoke_$1.mem ) & MON=$!
  timeout 1800 env AVITO_ARCH=votes AVITO_VOTES=$1 PYTHONPATH=$M4 AVITO_HOST_INPUTS=1 CUDA_VISIBLE_DEVICES=0 $PY scripts/04_train_member.py \
    configs/recipes/student_wide_noenc_f5n_hzf5n_hb.toml --seed 961 --member hz_vsmoke$1 --device cuda:0 --epochs 0.02 --out-dir $M4/smoke_out \
    > $L/h8_vsmoke_$1.log 2>&1
  rc=$?; kill $MON 2>/dev/null
  peak=$(awk -F', ' '$1 == 0 {print $2}' $L/h8_smoke_$1.mem | sort -n | tail -1)
  if [ -s "$M4/smoke_out/predictions/nn_hz_vsmoke$1_trainonly_val.npy" ] && [ -s "$M4/smoke_out/predictions/nn_hz_vsmoke$1_trainonly_test.npy" ]; then
    log "smoke $1 PASS (exit $rc, peak GPU0 ${peak:-?} MiB): $(grep -i -E 'val|ndcg' $L/h8_vsmoke_$1.log | tail -n 1 | cut -c1-120)"; rm -rf $M4/smoke_out; return 0
  fi
  log "smoke $1 FAILED (exit $rc, peak ${peak:-?} MiB): $(grep -m1 -E 'Error|error|nan' $L/h8_vsmoke_$1.log | cut -c1-160)"; rm -rf $M4/smoke_out; return 1
}
VARIANTS=""
smoke 4c && VARIANTS="4c"
smoke 4b && VARIANTS="4b $VARIANTS"
[ -n "$VARIANTS" ] || { log "STOP: both smokes failed"; fin; exit 1; }
# ---- 3. teachers, one pair per variant
EXPORT=""
for v in $VARIANTS; do
  t=${v#4}                                   # b / c
  log "teachers hz_v${t}951 (GPU 0) and hz_v${t}952 (GPU 1), recipe teacher_hard_label_noenc_f5n, model $v"
  train_member 0 $v teacher_hard_label_noenc_f5n_hb 951 hz_v${t}951 &
  P0=$!
  sleep 120
  train_member 1 $v teacher_hard_label_noenc_f5n_hb 952 hz_v${t}952
  wait $P0
  for m in hz_v${t}951 hz_v${t}952; do
    log "$m: $(grep -i -E 'val|ndcg' $L/${w}_${m#hz_}.log | tail -n 1 | cut -c1-150) | $(ls $R/predictions/nn_${m}_trainonly_*.npy 2>/dev/null | wc -l) prediction files"
  done
  EXPORT="$EXPORT hz_v${t}951 hz_v${t}952"
done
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
# ---- 4. gates: level within 0.0015 of the GitHub f5n teachers and corr <= 0.96
CHOICE=""
for v in $VARIANTS; do
  t=${v#4}
  [ -s $R/predictions/nn_hz_v${t}951_trainonly_val.npy ] && [ -s $R/predictions/nn_hz_v${t}952_trainonly_val.npy ] \
    || { log "model $v: a teacher has no val predictions -> skipped"; continue; }
  $PY -I $M4/hz_pool_gate2.py hz_v${t}951,hz_v${t}952 hz_t951f,hz_t952f 0.0015 0.96 > $L/h8_gate_$v.log 2>&1
  log "gate $v: $(grep -E '^pool|^GATE' $L/h8_gate_$v.log | tr '\n' ' ' | cut -c1-260)"
  [ -z "$CHOICE" ] && grep -q "^GATE GO" $L/h8_gate_$v.log && CHOICE=$v      # VARIANTS lists 4b first: 4b wins when both pass
done
[ -n "$CHOICE" ] || { log "no variant passed the gate -> no students (teachers exported)"; finish; }
# ---- 5. teacher file + students of the chosen variant
t=${CHOICE#4}
log "students of model $CHOICE"
env AVITO_ARCH=votes AVITO_VOTES=$CHOICE PYTHONPATH=$M4 AVITO_HOST_INPUTS=1 CUDA_VISIBLE_DEVICES=0 $PY scripts/05_build_teacher.py dump \
  $R/checkpoints/hz_v${t}951.pt $R/checkpoints/hz_v${t}952.pt --out-file artifacts/teachers/teacher_hzV$CHOICE.npy --device cuda:0 > $L/h8_dump.log 2>&1 \
  || { log "STOP: dump failed: $(tail -n 2 $L/h8_dump.log | tr '\n' ' ' | cut -c1-160)"; finish; }
$PY scripts/05_build_teacher.py average configs/recipes/teacher_hz_vote$CHOICE.toml > $L/h8_avg.log 2>&1 \
  || { log "STOP: average failed: $(tail -n 1 $L/h8_avg.log | cut -c1-160)"; finish; }
[ -s artifacts/teachers/teacher_hz_vote$CHOICE.npy ] || { log "STOP: no teacher_hz_vote$CHOICE.npy"; finish; }
log "teacher hz_vote$CHOICE built ($(tail -n 1 $L/h8_avg.log | cut -c1-120)); students hz_s${t}961 (GPU 0) and hz_s${t}962 (GPU 1)"
train_member 0 $CHOICE student_wide_noenc_f5n_hzvote${CHOICE}_hb 961 hz_s${t}961 &
P0=$!
sleep 120
train_member 1 $CHOICE student_wide_noenc_f5n_hzvote${CHOICE}_hb 962 hz_s${t}962
wait $P0
for m in hz_s${t}961 hz_s${t}962; do
  log "$m: $(grep -i -E 'val|ndcg' $L/${w}_${m#hz_}.log | tail -n 1 | cut -c1-150) | $(ls $R/predictions/nn_${m}_trainonly_*.npy 2>/dev/null | wc -l) prediction files"
done
EXPORT="$EXPORT hz_s${t}961 hz_s${t}962"
finish
