# Session 19, generation 14 (prepared 2026-11-12 ~05:20 UTC; start ONLY after a separate decision and a vast top-up).
# Lessons of 11-11/12: blend gains come from better members (ensemble size saturates at ~4), mixtures of content + vector
# students are the robust choice, 12-epoch students are still improving at the end (16 ep: +0.0012 in the past).
# PRE-REGISTERED rules (honest snap_val of the gen-13 students):
#   teacher-14 = z-avg of every gen-13 student (nn-173 / 176 / 177 / 178) with snap >= best gen-13 snap - 0.002
#   KD on test feeds for all students if nn-176 >= nn-173 - 0.0003 (NON-inferior on val: its benefit, if any, is on the
#   target distribution that val cannot show; Stacey & Rei 2024: KD on unlabeled target-domain data adds robustness to shift)
#   students (d192 4+3 SSL, KD w 2, snap 6 + long 12, states saved):
#     GPU 1: nn-179 vector (item2vec) 12 ep seed 801 | nn-180 vector 16 ep seed 801 (pair: length effect)
#     GPU 0: nn-181 vector 12 ep seed 801 + late-phase SAM (--sam-rho 0.05 --sam-from 0.8; pair of nn-179: SAM effect)
#            nn-182 vector 12 ep + --i2v-drop 0.3 seed 801 (pair of nn-179: vector dropout,
#            replaces the content-only 16-ep student: content-only runs -0.002 on val, the dropout student is a test + a
#            diverse teacher member)
#   (changed 2026-11-12 08:40 UTC before the start: nn-181 was a 2nd content-only seed; content-only students are
#    -0.002 on val (nn-178 vs nn-177), so one content member + a SAM test pay more; for gen-14 = option A)
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "^GEN13B_DONE" runs/s19_markers.log 2>/dev/null && grep -q "^PREP14A_DONE" runs/s19_markers.log 2>/dev/null; do sleep 60; done; sleep 30
SPLITS=$(for d in data/compact/train_*_*; do printf -- "--score-split %s " "$d"; done)
lane() { gpu=$1; shift; for r in "$@"; do [ -f runs/$r-tr/run.json ] || CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -I scripts/rescore_nn.py --run runs/$r --skip-test $SPLITS --out runs/$r-tr > runs/$r-tr.log 2>&1; echo "RESCORED $r"; done; }
lane 1 nn-177 &
lane 0 nn-178 &
wait
CFG=$(.venv/bin/python - <<'PY'
import json
snap = {}
for r in ("nn-173", "nn-176", "nn-177", "nn-178"):
    try:
        snap[r] = json.load(open(f"runs/{r}/run.json"))["snap_val"]
    except Exception:
        pass
best = max(snap.values())
members = [r for r, v in snap.items() if v >= best - 0.002]
kd = snap.get("nn-176", 0) >= snap.get("nn-173", 1) - 0.0003
print(",".join(members), "1" if kd else "0")
PY
)
MEMBERS=$(echo $CFG | cut -d' ' -f1); KDX=$(echo $CFG | cut -d' ' -f2)
echo "GEN14_CONFIG members=$MEMBERS kd_extra=$KDX" >> runs/s19_markers.log
CHUNKS=$(for d in data/compact/train_*_*; do printf -- "--split %s " "$d"; done)
RUNS=$(for r in ${MEMBERS//,/ }; do printf -- "--run runs/%s-tr " "$r"; done)
.venv/bin/python -I scripts/make_teacher.py $CHUNKS $RUNS --out runs/teacher14 > runs/teacher14.log 2>&1 || { echo TEACHER14_FAILED >> runs/s19_markers.log; exit 1; }
.venv/bin/python - <<PY
import numpy as np
off = np.load("data/compact/test/cand_off.npy"); cnt = np.diff(off); feed = np.repeat(np.arange(len(cnt)), cnt)
def z(x):
    m = np.bincount(feed, x) / cnt; c = x - m[feed]; return c / (np.sqrt(np.bincount(feed, c ** 2) / cnt)[feed] + 1e-6)
members = "$MEMBERS".split(",")
acc = sum(z(np.load(f"runs/{r}/test_scores_snap.npy").astype(np.float64)) for r in members) / len(members)
np.save("runs/teacher14/test_scores.npy", acc.astype(np.float32)); print("teacher14 test scores from", members)
PY
echo TEACHER14_DONE >> runs/s19_markers.log
KX=""; [ "$KDX" = 1 ] && KX="--kd-extra data/compact/test --kd-extra-times 4"
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
K="--amp fp16 --ema 0.999 --distill runs/teacher14 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states $KX"
ARCH="--cross-layers 4 --hist-layers 3 --d 192 --fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --hist-mask 0.15 --mask-aux 1.0"
( CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/train_nn.py $ALL $K $ARCH --epochs 12 --i2v-dir runs/i2v_tables --seed 801 --out runs/nn-179 > runs/nn-179.log 2>&1 &
  sleep 120
  CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/train_nn.py $ALL $K $ARCH --epochs 16 --i2v-dir runs/i2v_tables --seed 801 --out runs/nn-180 > runs/nn-180.log 2>&1 &
  wait ) &
( CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $K $ARCH --epochs 12 --i2v-dir runs/i2v_tables --sam-rho 0.05 --sam-from 0.8 --seed 801 --out runs/nn-181 > runs/nn-181.log 2>&1 &
  sleep 120
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $K $ARCH --epochs 12 --i2v-dir runs/i2v_tables --i2v-drop 0.3 --seed 801 --out runs/nn-182 > runs/nn-182.log 2>&1 &
  wait ) &
wait
echo GEN14_DONE >> runs/s19_markers.log
