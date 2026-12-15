#!/bin/bash
# h1 (26.11 ~22:00 MSK):
# hivaze STAGE 1 starts right after h0c, so the box does not idle until the morning decision. Per variant: dump the finished teachers'
# train scores (05_build_teacher dump, host-inputs loader), average them (centred per feed), then one width-192 distilled student:
# hz_s961 = as is (teachers hz_t95x, GPU 0), hz_s961f = + our f5n inputs (teachers hz_t95xf, GPU 1). Without f5n teachers GPU 1 trains a
# second as-is student (hz_s962). The morning read keeps the winning variant or stops both (kill by PID). Never reuses a member name.
# Outputs runs/hz_stage1/*.parquet (+ logs) -> local puller n137; markers "H1".
cd /workspace/hivaze || exit 1
log() { echo "H1 $(date -u +%H:%M) $*" >> /workspace/avito/runs/s19_markers.log; }
fin() { echo "H1 DONE" >> /workspace/avito/runs/s19_markers.log; }
PY=/workspace/hivaze/.venv/bin/python; L=/workspace/avito/runs; R=artifacts/runs; A=/workspace/agents/main/hivaze
export OMP_NUM_THREADS=12 NUMBA_NUM_THREADS=12 POLARS_MAX_THREADS=12 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
END=$(( $(date +%s) + 24 * 3600 )); MARK0=$(wc -l < $L/s19_markers.log)
log "armed (pid $$): stage 1 after h0c: teacher dumps + one width-192 student per variant"
until tail -n +$((MARK0 + 1)) $L/s19_markers.log | grep -Eq "^H0C [0-9]{2}:[0-9]{2} export: .*ready for pull|^H0C DONE"; do
  [ "$(date +%s)" -ge "$END" ] && { log "STOP: h0c never finished"; fin; exit 1; }; sleep 60; done
until ! pgrep -f "[0]4_train_member.py|[s]cripts/(train|rescore)_nn.py|[t]rain_nn_[a-z]*.py|[a-z]*_run.py" > /dev/null; do sleep 30; done
done_members() { ls $R/predictions 2>/dev/null | sed -n -E "s/^nn_(hz_t9[0-9]{2}$1)_trainonly_test\.npy$/\1/p" | tr '\n' ',' | sed 's/,$//'; }
ASIS=$(done_members ""); F5N=$(done_members "f")
[ -n "$ASIS" ] || { log "STOP: no finished as-is teacher"; fin; exit 1; }
[ "$(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9)" -ge 10 ] || { log "STOP: < 10 GB free for the dumps"; fin; exit 1; }
log "teachers: as is [$ASIS], f5n [${F5N:-none}]"
$PY -I $A/hz_stage1_setup.py "$ASIS" "$F5N" > $L/h1_setup.log 2>&1 || { log "STOP: setup failed: $(tail -n 1 $L/h1_setup.log | cut -c1-150)"; fin; exit 1; }
mkdir -p artifacts/teachers
dump() {  # GPU dump-file members -> artifacts/teachers/<dump-file>.npy + .n
  local ck="" m; for m in ${3//,/ }; do ck="$ck $R/checkpoints/$m.pt"; done
  [ -e artifacts/teachers/$2.npy ] && return 0
  AVITO_HOST_INPUTS=1 CUDA_VISIBLE_DEVICES=$1 $PY scripts/05_build_teacher.py dump $ck --out-file artifacts/teachers/$2.npy \
    --device cuda:0 > $L/h1_dump_$2.log 2>&1; }
dump 0 teacher_hzA "$ASIS" & PA=$!
PF=""; [ -n "$F5N" ] && { dump 1 teacher_hzF "$F5N" & PF=$!; }
wait $PA; rcA=$?; rcF=1; [ -n "$PF" ] && { wait $PF; rcF=$?; }
[ $rcA = 0 ] || { log "STOP: as-is dump failed: $(tail -n 2 $L/h1_dump_teacher_hzA.log | tr '\n' ' ' | cut -c1-150)"; fin; exit 1; }
[ -e artifacts/teachers/teacher_hz_asis.npy ] || $PY scripts/05_build_teacher.py average configs/recipes/teacher_hz_asis.toml > $L/h1_avg_asis.log 2>&1 \
  || { log "STOP: as-is average failed: $(tail -n 1 $L/h1_avg_asis.log | cut -c1-150)"; fin; exit 1; }
F5OK=0
if [ -n "$F5N" ] && [ $rcF = 0 ]; then
  { [ -e artifacts/teachers/teacher_hz_f5n.npy ] || $PY scripts/05_build_teacher.py average configs/recipes/teacher_hz_f5n.toml > $L/h1_avg_f5n.log 2>&1; } && F5OK=1 \
    || log "f5n average failed: $(tail -n 1 $L/h1_avg_f5n.log | cut -c1-150) -> second as-is student on GPU 1"
elif [ -n "$F5N" ]; then log "f5n dump failed: $(tail -n 2 $L/h1_dump_teacher_hzF.log | tr '\n' ' ' | cut -c1-150) -> second as-is student on GPU 1"; fi
log "teachers built (as is$( [ $F5OK = 1 ] && echo ' + f5n')); free $(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9) GB"
taken() { [ -e $R/checkpoints/$1.pt ] || [ -e $R/predictions/nn_$1_trainonly_val.npy ] || [ -e $R/predictions/nn_$1_trainonly_test.npy ]; }
s=961; while taken hz_s$s; do s=$((s + 1)); done; M0=hz_s$s; S0=$s
if [ $F5OK = 1 ] && ! taken hz_s961f; then M1=hz_s961f; C1=student_wide_noenc_f5n_hzf5n; S1=961
else s=$((S0 + 1)); while taken hz_s$s; do s=$((s + 1)); done; M1=hz_s$s; C1=student_wide_noenc_hzasis; S1=$s; fi
train_member() {  # GPU recipe seed member -> log runs/h1_<member without hz_>.log
  AVITO_HOST_INPUTS=1 CUDA_VISIBLE_DEVICES=$1 nice -n 0 $PY scripts/04_train_member.py configs/recipes/$2.toml \
    --seed $3 --member $4 --device cuda:0 > $L/h1_${4#hz_}.log 2>&1; }
log "training students $M0 (student_wide_noenc_hzasis, GPU 0) and $M1 ($C1, GPU 1)"
train_member 0 student_wide_noenc_hzasis $S0 $M0 &
P0=$!
sleep 120
train_member 1 $C1 $S1 $M1
wait $P0
for m in $M0 $M1; do
  log "$m: $(grep -i -E "val|ndcg" $L/h1_${m#hz_}.log | tail -n 1 | cut -c1-150) | $(ls $R/predictions/nn_${m}_trainonly_*.npy 2>/dev/null | wc -l) prediction files"
done
MEMBERS="$M0 $M1" $PY -I - <<'PYEOF' > $L/h1_export.log 2>&1
import os, sys
sys.path.insert(0, "/workspace/hivaze")
import numpy as np, polars as pl
from pathlib import Path
from avito_ranker.data.flatten import read_feeds, read_flat
out = Path("/workspace/avito/runs/hz_stage1"); out.mkdir(exist_ok=True)
for split in ("val", "test"):
    feeds = read_feeds(split); sizes = feeds["M"].to_numpy()
    fid = np.repeat(feeds["feed_id"].to_numpy(), sizes); item = read_flat(split, "cand_item_id", mmap=False)
    for m in os.environ["MEMBERS"].split():
        f = Path(f"/workspace/hivaze/artifacts/runs/predictions/nn_{m}_trainonly_{split}.npy")
        if f.exists():
            pl.DataFrame({"feed_id": fid.astype(np.int32), "item_id": np.asarray(item).astype(np.int32), "score": np.load(f).astype(np.float32)}).write_parquet(out / f"{m}_{split}.parquet")
            print(split, m, "written")
PYEOF
mkdir -p $L/hz_stage1
for f in h1_${M0#hz_}.log h1_${M1#hz_}.log h1_setup.log h1_dump_teacher_hzA.log h1_dump_teacher_hzF.log; do [ -f $L/$f ] && cp $L/$f $L/hz_stage1/; done
log "export: $(grep -c written $L/h1_export.log) parquet files ($(tail -n 1 $L/h1_export.log | cut -c1-100)); ready for pull (hz_stage1)"
t0=$(date +%s); until [ -f $L/H1_PULLED ]; do [ $(( $(date +%s) - t0 )) -ge 3600 ] && { log "no H1_PULLED within 60 min"; break; }; sleep 30; done
fin
