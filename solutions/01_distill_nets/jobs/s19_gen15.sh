# Session 19, generation 15 (prepared 2026-11-12 ~09:30 UTC; starts after GEN14_DONE + runs/GO15).
# Lessons of 11-12: the generation loop is driven by the DIVERSITY of the teacher's members; architecture variants of
# similar quality (depth 5+4, width d256) gave the best pair gains in gen-10 (+0.0007…0.0009) and were dropped in gens
# 11-13; vector students rank positives without a vector worse than content students (vector dropout).
# PRE-REGISTERED rules (honest snap_val of the gen-14 students):
#   epochs 16 if nn-180 (16 ep) >= nn-179 (12 ep) + 0.0008, else 12   (thresholds raised 11-12 ~10:30 UTC: a single
#   late SAM (--sam-rho 0.05 --sam-from 0.8) for all if nn-181 >= nn-179 + 0.0008   same-seed pair has sd ~0.0008-0.001)
#   KD on test feeds as decided for gen-14 (GEN14_CONFIG kd_extra)
#   teacher-15 = z-avg of the gen-14 students within 0.002 of the best
#   students (item2vec vectors, KD w 2, snap 6 + long 12, states saved):
#     GPU 1 (pair, d192): nn-183 base seed 1001 + FGE (--fge-epochs 2 --fge-cycles 4: the main-schedule outputs are
#            byte-identical to a plain run, the cyclic phase only ADDS *_scores_fge.npy) | nn-184 MULTI-VECTOR student
#            (item2vec 64 + audience 128 = 192-d table runs/multi_tables, jobs/s19_multi_tables.sh; 11-12
#            ~13:30 UTC; pair of nn-183: the gen-11 jump came from new item-vector inputs) seed 1001
#     GPU 0 (one at a time, bigger models): nn-185 deep (cross 5 / hist 4) seed 1001, then nn-186 wide d256 seed 1001
#            + --drop-path 0.1 (NOISY STUDENT: larger AND noisier than the teacher's members)
#     GPU 0 FIRST: nn-187 = base + EXPOSURE-HISTORY inputs (--xfeat-dir runs/xfeat_exposure,
#            scripts/build_exposure.py: what the user was shown before and skipped / interacted with; pair of nn-183,
#            seed 1001; alone on GPU 0 ≈ 3 h → the earliest gen-15 result); gen-15 ends ≈ 3 h later than planned
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "^GEN14_DONE" runs/s19_markers.log 2>/dev/null; do sleep 60; done; sleep 60
# start only after runs/GO15 (created by the local jobs/local/go15_when_funded.sh once the vast credit covers gen-15;
# separate decision 2026-11-12 ~10:20 UTC); without it by 2026-11-13 05:00 UTC: GEN15_SKIPPED (the finalizer then destroys the box)
GO_LIMIT=$(date -d "2026-11-13 05:00 UTC" +%s)
until [ -f runs/GO15 ] || [ "$(date +%s)" -ge "$GO_LIMIT" ]; do sleep 60; done
if [ ! -f runs/GO15 ]; then echo "GEN15_SKIPPED (no GO15: credit not topped up)" >> runs/s19_markers.log; exit 0; fi
echo GEN15_GO >> runs/s19_markers.log
SPLITS=$(for d in data/compact/train_*_*; do printf -- "--score-split %s " "$d"; done)
lane() { gpu=$1; shift; for r in "$@"; do [ -f runs/$r-tr/run.json ] || CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -I scripts/rescore_nn.py --run runs/$r --skip-test $SPLITS --out runs/$r-tr > runs/$r-tr.log 2>&1; echo "RESCORED $r"; done; }
lane 1 nn-179 nn-180 &
lane 0 nn-181 nn-182 &
wait
CFG=$(.venv/bin/python - <<'PY'
import json, re
snap = {}
for r in ("nn-179", "nn-180", "nn-181", "nn-182"):
    try:
        snap[r] = json.load(open(f"runs/{r}/run.json"))["snap_val"]
    except Exception:
        pass
base = snap.get("nn-179", 1.0)
epochs = 16 if snap.get("nn-180", 0) >= base + 0.0008 else 12
sam = snap.get("nn-181", 0) >= base + 0.0008
kdx = bool(re.findall(r"GEN14_CONFIG .*kd_extra=1", open("runs/s19_markers.log").read()))
best = max(snap.values())
members = [r for r, v in snap.items() if v >= best - 0.002]
# teacher rule (added 11-12 ~23:00 UTC after nn-179 finished at 0.39535, −0.0014 below gen-13's nn-173): val z-mean of
# three candidate teachers — gen-14 only (members above), gen-13 + gen-14, gen-13 only (= teacher-14) — the best wins;
# within 0.0003 of the best the newest is preferred (g14 > mixed > g13; only a clearly weaker newest generation is
# replaced); all members have train-chunk rescorings
import sys
import numpy as np
sys.path.insert(0, "src")
from avito.metric import ndcg_per_feed
off = np.load("data/compact/val/cand_off.npy"); y = np.load("data/compact/val/cand_target.npy")
cnt = np.diff(off); feed = np.repeat(np.arange(len(cnt)), cnt)
def z(x):
    x = x.astype(np.float64); m = np.bincount(feed, x) / cnt; c = x - m[feed]
    return c / (np.sqrt(np.bincount(feed, c ** 2) / cnt)[feed] + 1e-6)
def tval(rs):
    acc = sum(z(np.load(f"runs/{r}/val_scores_snap.npy")) for r in rs) / len(rs)
    return float(ndcg_per_feed(off, y, acc).mean())
g13 = ["nn-173", "nn-176", "nn-177"]
cands = {"g14": members, "mixed": g13 + members, "g13": g13}
vals = {k: tval(v) for k, v in cands.items()}
top = max(vals.values())
choice = next(k for k in ("g14", "mixed", "g13") if vals[k] >= top - 0.0003)
print(epochs, "1" if sam else "0", "1" if kdx else "0", ",".join(cands[choice]), choice,
      ",".join(f"{k}:{v:.5f}" for k, v in vals.items()))
PY
)
EP=$(echo $CFG | cut -d' ' -f1); SAMF=$(echo $CFG | cut -d' ' -f2); KDXF=$(echo $CFG | cut -d' ' -f3); MEMBERS=$(echo $CFG | cut -d' ' -f4)
TCHOICE=$(echo $CFG | cut -d' ' -f5); TVALS=$(echo $CFG | cut -d' ' -f6)
echo "GEN15_CONFIG epochs=$EP sam=$SAMF kd_extra=$KDXF teacher=$TCHOICE ($TVALS) members=$MEMBERS" >> runs/s19_markers.log
CHUNKS=$(for d in data/compact/train_*_*; do printf -- "--split %s " "$d"; done)
RUNS=$(for r in ${MEMBERS//,/ }; do printf -- "--run runs/%s-tr " "$r"; done)
.venv/bin/python -I scripts/make_teacher.py $CHUNKS $RUNS --out runs/teacher15 > runs/teacher15.log 2>&1 || { echo TEACHER15_FAILED >> runs/s19_markers.log; exit 1; }
.venv/bin/python - <<PY
import numpy as np
off = np.load("data/compact/test/cand_off.npy"); cnt = np.diff(off); feed = np.repeat(np.arange(len(cnt)), cnt)
def z(x):
    m = np.bincount(feed, x) / cnt; c = x - m[feed]; return c / (np.sqrt(np.bincount(feed, c ** 2) / cnt)[feed] + 1e-6)
members = "$MEMBERS".split(",")
acc = sum(z(np.load(f"runs/{r}/test_scores_snap.npy").astype(np.float64)) for r in members) / len(members)
np.save("runs/teacher15/test_scores.npy", acc.astype(np.float32)); print("teacher15 test scores from", members)
PY
echo TEACHER15_DONE >> runs/s19_markers.log
X=""; [ "$SAMF" = 1 ] && X="$X --sam-rho 0.05 --sam-from 0.8"; [ "$KDXF" = 1 ] && X="$X --kd-extra data/compact/test --kd-extra-times 4"
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
K="--amp fp16 --ema 0.999 --distill runs/teacher15 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs $EP --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states $X"
# multi-vector tables (jobs/s19_multi_tables.sh, started 11-12 13:42 UTC): wait for DONE / FAILED (at most 3 h);
# fallback if missing: nn-184 = item2vec + vector dropout 0.3 (replication of gen-14's nn-182 variant)
MT_LIMIT=$(( $(date +%s) + 10800 ))
until grep -q "^MULTI_TABLES_" runs/s19_markers.log 2>/dev/null || [ "$(date +%s)" -ge "$MT_LIMIT" ]; do sleep 60; done
if grep -q "^MULTI_TABLES_DONE" runs/s19_markers.log; then MT="--i2v-dir runs/multi_tables"; else MT="--i2v-dir runs/i2v_tables --i2v-drop 0.3"; fi
echo "GEN15_NN184 $MT" >> runs/s19_markers.log
COMMON="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --hist-mask 0.15 --mask-aux 1.0"
( CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/train_nn.py $ALL $K --i2v-dir runs/i2v_tables --cross-layers 4 --hist-layers 3 --d 192 $COMMON --fge-epochs 2 --fge-cycles 4 --seed 1001 --out runs/nn-183 > runs/nn-183.log 2>&1 &
  sleep 120
  CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/train_nn.py $ALL $K $MT --cross-layers 4 --hist-layers 3 --d 192 $COMMON --seed 1001 --out runs/nn-184 > runs/nn-184.log 2>&1 &
  wait
  # POLISH test (Layer 6 RecSys Challenge 2023, "Dropout Reduces Underfitting"):
  # two 2-epoch continuations of nn-183's best-val EMA weights at lr 1e-4 -> 1e-5, same seed, same teacher:
  # nn-188 = control (regularization as trained), nn-189 = --polish (dropout 0, no history masking / SSL);
  # runs in GPU 1's idle tail while GPU 0 finishes the wide student
  if [ -f runs/nn-183/model.pt ] && grep -q '"snap_val"' runs/nn-183/run.json; then
    CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/train_nn.py $ALL $K --i2v-dir runs/i2v_tables --init runs/nn-183 --epochs 2 --lr 1e-4 --seed 1001 --out runs/nn-188 > runs/nn-188.log 2>&1 &
    sleep 60
    CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/train_nn.py $ALL $K --i2v-dir runs/i2v_tables --init runs/nn-183 --epochs 2 --lr 1e-4 --polish --seed 1001 --out runs/nn-189 > runs/nn-189.log 2>&1 &
    wait
  fi ) &
( [ -f runs/xfeat_exposure/test_x.npy ] && CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $K --i2v-dir runs/i2v_tables --xfeat-dir runs/xfeat_exposure --cross-layers 4 --hist-layers 3 --d 192 $COMMON --seed 1001 --out runs/nn-187 > runs/nn-187.log 2>&1
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $K --i2v-dir runs/i2v_tables --cross-layers 5 --hist-layers 4 --d 192 $COMMON --seed 1002 --out runs/nn-185 > runs/nn-185.log 2>&1
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $K --i2v-dir runs/i2v_tables --cross-layers 4 --hist-layers 3 --d 256 $COMMON --drop-path 0.1 --seed 1003 --out runs/nn-186 > runs/nn-186.log 2>&1 ) &
wait
echo GEN15_DONE >> runs/s19_markers.log
