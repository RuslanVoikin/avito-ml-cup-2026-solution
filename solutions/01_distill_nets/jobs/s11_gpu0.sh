# Session 11 (long students of teacher-3, --fast, 16 ep), GPU 0 after teacher-3 is rebuilt (jobs/s10_teacher3.sh):
#   nn-104 = nn-75's recipe (4+3, fp32 head, no SSL; teacher-2 version 0.39077), seed 31
#   nn-105 = nn-85's recipe (small d 192; teacher-2 version 24 ep 0.39065), seed 32
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0
until grep -q "^TEACHER3_DONE" runs/s10_teacher3-job.log 2>/dev/null; do sleep 30; done
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
K="--amp fp16 --ema 0.999 --distill runs/teacher3 --distill-form softmax --eval-every 8000 --epochs 16 --fast"
.venv/bin/python -I scripts/train_nn.py $ALL $K --distill-weight 2.0 --cross-layers 4 --hist-layers 3 --fp32-head --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --seed 31 --out runs/nn-104 > runs/nn-104.log 2>&1 &
.venv/bin/python -I scripts/train_nn.py $ALL $K --distill-weight 2.0 --hist-layers 1 --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --d 192 --seed 32 --out runs/nn-105 > runs/nn-105.log 2>&1 &
wait
echo GPU0_DONE
