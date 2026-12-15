# Session 8 extension: PSD-style distillation gating (arXiv 2607.27055: drop distillation for the batch's feeds with
# the largest teacher-student KL, δ 0.8). nn-80 = the nn-60 recipe (2 + 1, item tower 4× / 3, cross-head 2, w 2, seed 2,
# 4 ep) distilled from runs/teacher-pf with --distill-gate 0.8; paired with nn-71 (teacher-pf, no gate) and nn-60. GPU 1 after NN75_DONE.
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=1
until grep -q "^NN75_DONE" runs/s8x_b-job.log 2>/dev/null; do sleep 60; done
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
.venv/bin/python -I scripts/train_nn.py $TRAIN --amp fp16 --ema 0.999 --distill runs/teacher-pf --distill-form softmax --distill-weight 2.0 --distill-gate 0.8 --eval-every 8000 --epochs 4 --hist-layers 1 --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --seed 2 --out runs/nn-80 > runs/nn-80.log 2>&1
echo NN-80_DONE | tr -d -
