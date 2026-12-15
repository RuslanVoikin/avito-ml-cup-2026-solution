# Session 10 gate: 4 students of teacher-3 (nn-60 recipe, KD w 2, 4 ep, --fast; seeds 2 / 3 / 4 / 5) vs the teacher-2
# student band (nn-60 / nn-93 seed 2: 0.38893 / 0.38848, nn-96 / nn-99 seed 3: 0.38782 / 0.38804; mean 0.3883 ± 0.0005).
# Pass if the teacher-3 mean is >= 0.3893.
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "^TEACHER3_DONE" runs/s10_teacher3-job.log 2>/dev/null; do sleep 30; done
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
R="--amp fp16 --ema 0.999 --eval-every 8000 --epochs 4 --hist-layers 1 --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --distill-weight 2.0 --distill runs/teacher3 --distill-form softmax --fast"
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $R --seed 2 --out runs/nn-100 > runs/nn-100.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/train_nn.py $ALL $R --seed 3 --out runs/nn-101 > runs/nn-101.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $R --seed 4 --out runs/nn-102 > runs/nn-102.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/train_nn.py $ALL $R --seed 5 --out runs/nn-103 > runs/nn-103.log 2>&1 &
wait
echo STUDENTS_DONE
