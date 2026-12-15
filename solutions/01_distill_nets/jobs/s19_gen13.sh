# Session 19, phase 3 (prepared 2026-11-11 10:20 UTC; same box, back-to-back generations): GENERATION 13.
# Starts after MCDROP_DONE (end of phase 2 ≈ 02:00-04:00 UTC 11-12). PRE-REGISTERED rules (honest snap_val):
#   vectors: the best of nn-169 (gen-12 base vectors) / nn-171 (GPSD-v2) / nn-172 (audience); a challenger replaces the base
#            only if it beats nn-169 by >= 0.0003
#   PEP gates: on if nn-170 (nn-169 + --pep-gates) beats nn-169 by >= 0.0003
#   teacher-13 = z-avg of every honest member on the box with snap_val >= 0.3930 among nn-159 / 162 / 163 / 165-172,
#                reduced to the gen-12 members alone if that is not worse on val (newest-generation rule, added 11-11)
#   students (d192 4+3 SSL, KD w 2 from teacher-13, 12 ep, snap 6 + long 12):
#     GPU 1: nn-173 best config seed 601 | nn-174 best config seed 602
#     GPU 0: nn-175 best config + --drop-path 0.1 seed 601 (pair: nn-173, stochastic depth / Noisy Student)
#            nn-176 best config + --kd-extra test x4 seed 601 (pair: nn-173, KD on unlabeled test feeds with teacher-13's
#                   test predictions = z-mean of the members' test snapshots)
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "^MCDROP_DONE" runs/s19_markers.log 2>/dev/null; do sleep 60; done; sleep 60
SPLITS=$(for d in data/compact/train_*_*; do printf -- "--score-split %s " "$d"; done)
lane() { gpu=$1; shift; for r in "$@"; do [ -f runs/$r-tr/run.json ] || CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -I scripts/rescore_nn.py --run runs/$r --skip-test $SPLITS --out runs/$r-tr > runs/$r-tr.log 2>&1; echo "RESCORED $r"; done; }
lane 0 nn-169 nn-171 &
lane 1 nn-170 nn-172 &
wait
CFG=$(.venv/bin/python - <<'PY'
import json
snap = {}
for r in ("nn-159", "nn-162", "nn-163", "nn-165", "nn-166", "nn-167", "nn-168", "nn-169", "nn-170", "nn-171", "nn-172"):
    try:
        snap[r] = json.load(open(f"runs/{r}/run.json"))["snap_val"]
    except Exception:
        pass
cfg169 = json.load(open("runs/nn-169/run.json"))
vec, best = cfg169.get("i2v_dir") or "runs/gpsd_tables_full", snap.get("nn-169", 0)
for r, tables in (("nn-171", "runs/gpsd2_tables_full"), ("nn-172", "runs/aud_tables")):
    if snap.get(r, 0) >= snap.get("nn-169", 0) + 0.0003 and snap.get(r, 0) > best:
        vec, best = tables, snap[r]
pep = snap.get("nn-170", 0) >= snap.get("nn-169", 0) + 0.0003
members = [r for r, v in snap.items() if v >= 0.3930]
print(vec, "1" if pep else "0", ",".join(members))
PY
)
VEC=$(echo $CFG | cut -d' ' -f1); PEP=$(echo $CFG | cut -d' ' -f2); MEMBERS=$(echo $CFG | cut -d' ' -f3)
# newest-generation rule (added 2026-11-11, as for teacher-12): gen-12 members alone if their val snapshot z-mean is not
# worse than the full set's (jobs/s19_teacher_rule.py)
NEW=$(echo $MEMBERS | tr ',' '\n' | grep -E '^nn-(169|170|171|172)$' | paste -sd, -)
OLD=$(echo $MEMBERS | tr ',' '\n' | grep -vE '^nn-(169|170|171|172)$' | paste -sd, -)
if [ -n "$NEW" ] && [ -n "$OLD" ]; then
  T13=$(.venv/bin/python -I jobs/s19_teacher_rule.py --new "$NEW" --old "$OLD" 2> runs/teacher13_rule.log)
  [ -n "$T13" ] && MEMBERS=$(echo $T13 | tr ' ' ',')
fi
echo "GEN13_CONFIG vectors=$VEC pep=$PEP members=$MEMBERS" >> runs/s19_markers.log
PEPFLAG=""; [ "$PEP" = 1 ] && PEPFLAG="--pep-gates"
CHUNKS=$(for d in data/compact/train_*_*; do printf -- "--split %s " "$d"; done)
RUNS=$(for r in ${MEMBERS//,/ }; do printf -- "--run runs/%s-tr " "$r"; done)
.venv/bin/python -I scripts/make_teacher.py $CHUNKS $RUNS --out runs/teacher13 > runs/teacher13.log 2>&1
# teacher-13 on the unlabeled test feeds (for --kd-extra): z-mean of the members' test snapshots
.venv/bin/python - <<PY
import numpy as np
off = np.load("data/compact/test/cand_off.npy"); cnt = np.diff(off); feed = np.repeat(np.arange(len(cnt)), cnt)
def z(x):
    m = np.bincount(feed, x) / cnt; c = x - m[feed]; return c / (np.sqrt(np.bincount(feed, c ** 2) / cnt)[feed] + 1e-6)
members = "$MEMBERS".split(",")
acc = sum(z(np.load(f"runs/{r}/test_scores_snap.npy").astype(np.float64)) for r in members) / len(members)
np.save("runs/teacher13/test_scores.npy", acc.astype(np.float32)); print("teacher13 test scores from", members)
PY
echo TEACHER13_DONE >> runs/s19_markers.log
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
K="--amp fp16 --ema 0.999 --distill runs/teacher13 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 12 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states"
ARCH="--cross-layers 4 --hist-layers 3 --d 192 --fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --hist-mask 0.15 --mask-aux 1.0"
( CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/train_nn.py $ALL $K $ARCH --i2v-dir $VEC $PEPFLAG --seed 601 --out runs/nn-173 > runs/nn-173.log 2>&1 &
  sleep 180
  CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/train_nn.py $ALL $K $ARCH --i2v-dir $VEC $PEPFLAG --seed 602 --out runs/nn-174 > runs/nn-174.log 2>&1 &
  wait ) &
( CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $K $ARCH --i2v-dir $VEC $PEPFLAG --drop-path 0.1 --seed 601 --out runs/nn-175 > runs/nn-175.log 2>&1 &
  sleep 180
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $K $ARCH --i2v-dir $VEC $PEPFLAG --kd-extra data/compact/test --kd-extra-times 4 --seed 601 --out runs/nn-176 > runs/nn-176.log 2>&1 &
  wait ) &
wait
echo GEN13_DONE >> runs/s19_markers.log
