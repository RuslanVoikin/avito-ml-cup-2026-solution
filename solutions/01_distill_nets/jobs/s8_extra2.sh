# Session 8: one more capacity probe for the GPU 1 slot that frees up after nn-65 (nn-57 still trains until ≈ 09:00
# UTC): nn-68 = nn-59 config + 3 candidate self-attention layers (2 by default; 4 lost −0.0012 without distillation).
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=1
until grep -q "^NN65_DONE" runs/s8_g1-job.log 2>/dev/null; do sleep 60; done
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
.venv/bin/python -I scripts/train_nn.py $TRAIN --amp fp16 --ema 0.999 --distill runs/teacher2 --distill-form softmax --distill-weight 1.0 --eval-every 8000 --epochs 4 --hist-layers 1 --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --self-layers 3 --seed 2 --out runs/nn-68 > runs/nn-68.log 2>&1
echo NN68_DONE
