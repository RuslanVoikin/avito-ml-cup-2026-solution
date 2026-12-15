# Session 12, generation 5 (queued 2026-11-05 morning, starts by itself):
#   teacher-5 = z-avg of the gen-4 long NON-SSL students nn-118 / 119 / 120 (same design as the winning teacher-4s; the
#   slower SSL student nn-121 goes into the blend only) — a member more than 0.0025 below the best of them is dropped.
#   KD weight from the 4-ep gates on teacher-4s, paired by seed: w 2 = nn-116 / 117 (mean 0.390848, local), w 4 = nn-122 /
#   123, w 8 = nn-124 / 125 → the best mean; another weight than 4 only if it beats w 4 by ≥ 0.0003 (pre-registered).
#   Students (16 ep, --fast, teacher-5): GPU 0 nn-126 (3+2, seed 51) + nn-127 (4+3, seed 52) once its gen-4 runs and
#   gates are done; GPU 1 nn-128 (small d 192, seed 53) + nn-129 (4+3 decoupled SSL, seed 54) once nn-121 and the
#   w 8 gates are done.
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
done_run() { [ -f runs/$1/run.json ] && grep -q '"best_val"' runs/$1/run.json; }
val() { grep -o '"best_val": [0-9.]*' runs/$1/run.json | awk '{print $2}'; }
SPLITS=$(for d in data/compact/train_*_*; do printf -- "--score-split %s " "$d"; done)
# Memory: two trainings take 18-19 GB of a 4090, a rescoring job needs ~5 GB more → rescore only after the gates, on
# GPU 0 (then at most nn-119 runs there); the students wait for the gates' KD weight anyway.
until grep -q "^GATES_DONE" runs/s12_gates-job.log 2>/dev/null; do sleep 60; done
for r in nn-118 nn-120 nn-119; do until done_run $r; do sleep 60; done
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/rescore_nn.py --run runs/$r --skip-test $SPLITS --out runs/$r-tr > runs/$r-tr.log 2>&1
  echo "RESCORED $r"; done
best=$(for r in nn-118 nn-119 nn-120; do val $r; done | sort -g | tail -1)
MEMBERS=$(for r in nn-118 nn-119 nn-120; do awk -v v=$(val $r) -v b=$best 'BEGIN { exit !(v >= b - 0.0025) }' && printf -- "--run runs/%s-tr " $r; done)
echo "teacher-5 members: $MEMBERS (best $best)"
CHUNKS=$(for d in data/compact/train_*_*; do printf -- "--split %s " "$d"; done)
.venv/bin/python -I scripts/make_teacher.py $CHUNKS $MEMBERS --out runs/teacher5 > runs/teacher5.log 2>&1
echo TEACHER5_DONE
W=$(.venv/bin/python -I - <<'PY'
import json
def v(r): return json.load(open(f"runs/{r}/run.json"))["best_val"]
means = {2: 0.390848, 4: (v("nn-122") + v("nn-123")) / 2, 8: (v("nn-124") + v("nn-125")) / 2}
best = max(means, key=means.get)
print(best if best == 4 or means[best] >= means[4] + 0.0003 else 4)
PY
)
echo "KD weight for generation 5: $W"
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
K="--amp fp16 --ema 0.999 --distill runs/teacher5 --distill-form softmax --distill-weight $W --eval-every 8000 --epochs 16 --fast"
( until done_run nn-119 && done_run nn-123; do sleep 60; done
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $K --cross-layers 3 --hist-layers 2 --fp32-head --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --seed 51 --out runs/nn-126 > runs/nn-126.log 2>&1 &
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $K --cross-layers 4 --hist-layers 3 --fp32-head --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --seed 52 --out runs/nn-127 > runs/nn-127.log 2>&1 &
  wait ) &
( until done_run nn-121 && done_run nn-125; do sleep 60; done
  CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/train_nn.py $ALL $K --hist-layers 1 --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --d 192 --seed 53 --out runs/nn-128 > runs/nn-128.log 2>&1 &
  CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/train_nn.py $ALL $K --cross-layers 4 --hist-layers 3 --fp32-head --hist-mask 0.15 --mask-aux 1.0 --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --seed 54 --out runs/nn-129 > runs/nn-129.log 2>&1 &
  wait ) &
wait
echo GEN5_DONE
