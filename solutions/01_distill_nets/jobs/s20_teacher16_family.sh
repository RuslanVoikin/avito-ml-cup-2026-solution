#!/bin/bash
# Gen-16 in one GPU day (2026-11-14; research round 21): the family of four multi-vector students trained
# under TEACHER-16 = the three multi students of #66 (nn-184, nn-192, nn-194) instead of teacher-15.
#   0. disk: the dead / rebuildable list (42 GB) + the leaky runs/multi_tables (58 GB)
#   1. leak-free audience (build_audience.py --drop-shown) -> runs/multi_clean_tables (item2vec 64 + clean audience 128)
#      + the round-18 direct leak test of the clean audience (gate: not LEAK)
#   2. teacher-16 logits: nn-184 / nn-192 / nn-194 re-scored on the train chunks with the CLEAN tables (round 18: leaky
#      tables would carry the users' own contacts into the distillation targets)
#   3. checks (gates): teacher-16 val ensemble; on train rows whose item is in a later history of the same user (leak rows)
#      the contacts' within-feed z gap must not exceed teacher-15's by more than 0.05
#   4. family: nn-195 / nn-196 (seed 1201, --end-by-page off / on) on GPU 0, nn-197 / nn-198 (seed 1202, off / on) on
#      GPU 1; clean multi tables, teacher-16, 12 epochs, the gen-15 recipe; a 3-minute GPU smoke run first.
# Read-out (fixed in advance, round 21): --end-by-page by the round-18 rule; B7 (3 + 4 multi students, Gx recipe) is the
# first final if val >= B + 0.0002 and its paired public probe does not contradict it; the second final stays B (#66).
# Box (2026-11-14): Spain 2×4090 old box (the stopped box could not get its GPUs back; data copied
# with vastai copy). The vector tables are memory-mapped (one shared copy for the four students; checked below). Depth
# (round 21/22 factor 5+4) is NOT in this family: two 4+3 students already fill 23.1 of 24 GB per GPU, a deep one more.
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "T16 $*" >> runs/s19_markers.log; }
free_gb() { df -BG --output=avail /workspace | tail -1 | tr -dc '0-9'; }
SPLITS=$(ls -d data/compact/train_*_* | tr '\n' ' ')" data/compact/val data/compact/test"
TRAIN=$(ls -d data/compact/train_*_* | tr '\n' ' ')
log "started ($(free_gb) GB free)"
# 0. disk
for p in runs/gpsd2_tables_full runs/gpsd2_model_full/table_raw.npy runs/gpsd_model_full runs/xfeat_uprev runs/i2v_eng \
         runs/teacher11 runs/teacher12 runs/teacher13 runs/teacher13m runs/aud_small_model runs/multi_tables \
         runs/i2v_imputed_replace runs/i2v_imputed_tables; do
  [ -e "$p" ] && rm -rf -- "$p" && echo "deleted $p" >> runs/s20_t16.log
done
log "disk freed ($(free_gb) GB free)"
# 1. clean audience + clean multi tables (+ the direct leak test in parallel)
ARGS=$(for d in $SPLITS; do printf -- "--split %s " "$d"; done)
[ -f runs/aud5_clean_model/vectors.npy ] || nice -n 5 .venv/bin/python -I scripts/build_audience.py $ARGS --out runs/aud5_clean_model --drop-shown > runs/aud5_clean_model.log 2>&1
[ -f runs/aud5_clean_model/vectors.npy ] || { log "FAILED: clean audience model"; exit 1; }
nice -n 10 .venv/bin/python -I runs/proposals/r18_vector_leak_direct.py runs/aud5_clean_model user data/compact/train_448_511 > runs/t16_leak_clean_audience.txt 2>&1 &
LEAKPID=$!
mkdir -p runs/multi_clean_tables runs/multi_clean_logs
for d in $SPLITS; do
  nice -n 5 .venv/bin/python -I scripts/build_multi_tables.py runs/multi_clean_tables runs/i2v_model,runs/aud5_clean_model "$d" > "runs/multi_clean_logs/$(basename "$d").log" 2>&1 &
done
wait
[ "$(ls runs/multi_clean_tables/*_i2v.npz 2>/dev/null | wc -l)" = 10 ] || { log "FAILED: clean multi tables"; exit 1; }
LEAKV=$(grep -o "difference-in-differences.*" runs/t16_leak_clean_audience.txt | tail -1)
log "clean multi tables built ($(free_gb) GB free); clean audience direct leak test: ${LEAKV:-missing}"
case "$LEAKV" in *"-> LEAK"*) log "STOP: the clean audience still leaks"; exit 1 ;; esac
# the students read the tables as copy-on-write memory maps (nn._npz_mapped, 2026-11-14): check one full-size (zip64) train
# chunk against np.load before anything trains on them
MMAP=$(.venv/bin/python -I - <<'PY'
import numpy as np
from avito.nn import _npz_mapped
path, keys = "runs/multi_clean_tables/train_448_511_i2v.npz", ("table", "cand_idx", "hist_idx")
mapped = _npz_mapped(path, keys)
with np.load(path) as z:
    same = all(isinstance(m, np.memmap) and m.dtype == z[k].dtype and np.array_equal(m, z[k]) for m, k in zip(mapped, keys))
print(int(same), " ".join(f"{k} {tuple(m.shape)}" for m, k in zip(mapped, keys)))
PY
)
log "memory-mapped table check: ${MMAP:-failed}"
[ "${MMAP%% *}" = 1 ] || { log "STOP: memory-mapped tables differ from np.load"; exit 1; }
# 2. teacher-16 logits with the clean tables (two GPU lanes)
SCORE=$(for d in $TRAIN; do printf -- "--score-split %s " "$d"; done)
rescore() {  # rescore <gpu> <run> <tables>
  [ -f "runs/$2-trc/run.json" ] || CUDA_VISIBLE_DEVICES=$1 .venv/bin/python -I scripts/rescore_nn.py --run "runs/$2" --skip-test $SCORE --i2v-dir "$3" --out "runs/$2-trc" > "runs/$2-trc.log" 2>&1
}
( rescore 0 nn-184 runs/multi_clean_tables; rescore 0 nn-194 runs/multi_clean_tables,runs/aud_small_tables ) &
( rescore 1 nn-192 runs/multi_clean_tables ) &
wait
for r in nn-184 nn-192 nn-194; do
  [ "$(ls runs/$r-trc/train_*_scores.npy 2>/dev/null | wc -l)" = 8 ] || { log "FAILED: train re-scoring of $r (runs/$r-trc.log)"; exit 1; }
done
CHUNKS=$(for d in $TRAIN; do printf -- "--split %s " "$d"; done)
.venv/bin/python -I scripts/make_teacher.py $CHUNKS --run runs/nn-184-trc --run runs/nn-192-trc --run runs/nn-194-trc --out runs/teacher16 > runs/teacher16.log 2>&1 || { log "FAILED: make_teacher"; exit 1; }
# 3. checks
CHECK=$(.venv/bin/python -I - <<'PY'
import sys
import numpy as np
sys.path.insert(0, "runs/proposals")
from avito.io import Split
from avito.metric import ndcg_per_feed
from r18_vector_leak_direct import leak_rows
v = Split("data/compact/val"); off = np.asarray(v.cand_off); y = np.asarray(v.cand_target)
cnt = np.diff(off); feed = np.repeat(np.arange(len(cnt)), cnt)
def z(x, feed, cnt):
    x = x.astype(np.float64); m = np.bincount(feed, x) / cnt; c = x - m[feed]
    return c / (np.sqrt(np.bincount(feed, c ** 2) / cnt)[feed] + 1e-6)
members = ["nn-184", "nn-192", "nn-194"]
val_clean = float(ndcg_per_feed(off, y, sum(z(np.load(f"runs/{r}-trc/val_scores.npy"), feed, cnt) for r in members) / 3).mean())
val_snap = float(ndcg_per_feed(off, y, sum(z(np.load(f"runs/{r}/val_scores_snap.npy"), feed, cnt) for r in members) / 3).mean())
s = Split("data/compact/train_448_511"); toff = np.asarray(s.cand_off); tcnt = np.diff(toff); tfeed = np.repeat(np.arange(len(tcnt)), tcnt)
ty = np.asarray(s.cand_target) > 0; leak = leak_rows(s)
gaps = {}
for t in ("teacher15", "teacher16"):
    zt = z(np.load(f"runs/{t}/train_448_511_scores.npy"), tfeed, tcnt)
    gaps[t] = float(zt[ty & leak].mean() - zt[ty & ~leak].mean())
ok = gaps["teacher16"] <= gaps["teacher15"] + 0.05
print(f"{int(ok)} teacher-16 val (final weights, clean tables) {val_clean:.5f}, honest snapshots {val_snap:.5f}; "
      f"leak-row contact z gap teacher-15 {gaps['teacher15']:+.3f}, teacher-16 {gaps['teacher16']:+.3f}")
PY
)
log "checks: ${CHECK#* }"
[ "${CHECK%% *}" = 1 ] || { log "STOP: teacher-16 leak-row gap above teacher-15 + 0.05"; exit 1; }
# 4. the family
ALL=$(for d in $TRAIN; do printf -- "--train %s " "$d"; done)
K="--amp fp16 --ema 0.999 --distill runs/teacher16 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 12 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states"
COMMON="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --hist-mask 0.15 --mask-aux 1.0"
T=runs/multi_clean_tables
rm -rf runs/smoke-family
KS="${K/--eval-every 8000/--eval-every 300}"
CUDA_VISIBLE_DEVICES=0 timeout 1800 .venv/bin/python -I scripts/train_nn.py --train data/compact/train_000_063 $KS --max-minutes 3 --i2v-dir $T --cross-layers 4 --hist-layers 3 --d 192 $COMMON --end-by-page --seed 1 --out runs/smoke-family > runs/smoke-family.log 2>&1
if [ $? != 0 ] || ! python3 -c "import json,sys; sys.exit(0 if json.load(open('runs/smoke-family/run.json')).get('end_by_page') else 1)" 2>/dev/null; then
  log "STOP: GPU smoke run failed (runs/smoke-family.log)"; exit 1
fi
rm -rf runs/smoke-family
log "smoke OK; starting nn-195..198 (teacher-16, clean multi tables)"
student() {  # student <gpu> <out> <seed> [extra options]
  gpu=$1; out=$2; seed=$3; shift 3
  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -I scripts/train_nn.py $ALL $K --i2v-dir $T --cross-layers 4 --hist-layers 3 --d 192 $COMMON "$@" --seed "$seed" --out "runs/$out" > "runs/$out.log" 2>&1
}
[ -e runs/nn-195 ] || student 0 nn-195 1201 &
sleep 60
[ -e runs/nn-196 ] || student 0 nn-196 1201 --end-by-page &
sleep 60
[ -e runs/nn-197 ] || student 1 nn-197 1202 &
sleep 60
[ -e runs/nn-198 ] || student 1 nn-198 1202 --end-by-page &
wait
log DONE
