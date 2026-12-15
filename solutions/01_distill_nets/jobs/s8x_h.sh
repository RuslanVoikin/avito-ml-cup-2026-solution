# Session 8 extension: PSD-style distillation gating (arXiv 2607.27055: drop distillation for the batch's feeds with
# the largest teacher-student KL, δ 0.8). nn-81 = the nn-60 recipe (2 + 1, item tower 4× / 3, cross-head 2, w 2, seed 2,
# 4 ep) distilled from runs/teacher2 with --distill-gate 0.8; paired with nn-60 (teacher-2, no gate). GPU 0 after NN79_DONE.
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0
until grep -q "^NN79_DONE" runs/s8x_f-job.log 2>/dev/null; do sleep 60; done
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
.venv/bin/python -I scripts/train_nn.py $TRAIN --amp fp16 --ema 0.999 --distill runs/teacher2 --distill-form softmax --distill-weight 2.0 --distill-gate 0.8 --eval-every 8000 --epochs 4 --hist-layers 1 --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --seed 2 --out runs/nn-81 > runs/nn-81.log 2>&1
echo NN-81_DONE | tr -d -
