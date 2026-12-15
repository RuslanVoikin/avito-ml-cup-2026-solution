# Session 8 extension, GPU 0 slot B after nn-73: nn-77 = depth 3 + 2, fp32 head, item tower 4× / 3, cross-head 2,
# NO SSL, weight 2, 12 ep, seed 13; the teacher dir is written to runs/b4_teacher.txt after nn-71 (teacher-pf if the
# privileged-future student beat nn-60, else teacher-2).
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0
until grep -q "^NN73_DONE" runs/s8_w2a-job.log 2>/dev/null && [ -s runs/b4_teacher.txt ]; do sleep 60; done
TEACHER=$(cat runs/b4_teacher.txt)
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
.venv/bin/python -I scripts/train_nn.py $TRAIN --amp fp16 --ema 0.999 --distill $TEACHER --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 12 --cross-layers 3 --hist-layers 2 --fp32-head --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --seed 13 --out runs/nn-77 > runs/nn-77.log 2>&1
echo NN77_DONE
