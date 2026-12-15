# Session 11 night: replace the GPU-1 half of the teacher-4 gate. On val the 3 teacher-3 students alone (nn-104 / 105 /
# 106, z-avg) score 0.39292 — above teacher-3's 7 members (0.39212) and the 8-member teacher-4 (0.39236) → teacher-4s =
# z-avg of nn-104 / 105 / 106 is the stronger next-generation teacher. nn-114 / 115 (teacher-4, seeds 4 / 5) are skipped
# (out dirs pre-created); instead nn-116 / 117 = the same student recipe with --distill runs/teacher4s, seeds 2 / 3 →
# paired by seed with nn-100 / 101 (teacher-3) and nn-112 / 113 (teacher-4).
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CHUNKS=$(for d in data/compact/train_*_*; do printf -- "--split %s " "$d"; done)
.venv/bin/python -I scripts/make_teacher.py $CHUNKS --run runs/nn-104-tr --run runs/nn-105-tr --run runs/nn-106-tr --out runs/teacher4s > runs/teacher4s.log 2>&1
echo TEACHER4S_DONE
until grep -q "^GATES_DONE" runs/s11_gates-job.log 2>/dev/null; do sleep 60; done
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
R="--amp fp16 --ema 0.999 --eval-every 8000 --epochs 4 --hist-layers 1 --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --distill-weight 2.0 --distill runs/teacher4s --distill-form softmax --fast"
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/train_nn.py $ALL $R --seed 2 --out runs/nn-116 > runs/nn-116.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/train_nn.py $ALL $R --seed 3 --out runs/nn-117 > runs/nn-117.log 2>&1 &
wait
echo T4S_DONE
