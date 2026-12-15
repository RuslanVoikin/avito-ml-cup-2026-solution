# Session 12 (generation 4), GPU 0 after teacher-4s: long students at KD weight 4 (w 4 +0.0008 over w 2 with teacher-3):
#   nn-118 = nn-106's recipe (3+2, fp32 head, no SSL; gen-3 0.39206), seed 41
#   nn-119 = nn-104's recipe (4+3, fp32 head, no SSL; gen-3 0.39183), seed 42
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0
until grep -q "^TEACHER4S_DONE" runs/s12_teacher-job.log 2>/dev/null; do sleep 30; done
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
K="--amp fp16 --ema 0.999 --distill runs/teacher4s --distill-form softmax --distill-weight 4.0 --eval-every 8000 --epochs 16 --fast"
.venv/bin/python -I scripts/train_nn.py $ALL $K --cross-layers 3 --hist-layers 2 --fp32-head --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --seed 41 --out runs/nn-118 > runs/nn-118.log 2>&1 &
.venv/bin/python -I scripts/train_nn.py $ALL $K --cross-layers 4 --hist-layers 3 --fp32-head --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --seed 42 --out runs/nn-119 > runs/nn-119.log 2>&1 &
wait
echo GPU0_DONE
