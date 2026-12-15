# Session 11 (long students of teacher-3, --fast, 16 ep), GPU 1 after teacher-3:
#   nn-106 = nn-77's recipe (3+2, fp32 head, no SSL; teacher-2 version 0.39073), seed 33
#   nn-107 = nn-58's recipe (small d 128) at distill weight 1 (the w 1 students carried the blend's diversity), seed 34
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=1
until grep -q "^TEACHER3_DONE" runs/s10_teacher3-job.log 2>/dev/null; do sleep 30; done
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
K="--amp fp16 --ema 0.999 --distill runs/teacher3 --distill-form softmax --eval-every 8000 --epochs 16 --fast"
.venv/bin/python -I scripts/train_nn.py $ALL $K --distill-weight 2.0 --cross-layers 3 --hist-layers 2 --fp32-head --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --seed 33 --out runs/nn-106 > runs/nn-106.log 2>&1 &
.venv/bin/python -I scripts/train_nn.py $ALL $K --distill-weight 1.0 --hist-layers 1 --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --seed 34 --out runs/nn-107 > runs/nn-107.log 2>&1 &
wait
echo GPU1_DONE
