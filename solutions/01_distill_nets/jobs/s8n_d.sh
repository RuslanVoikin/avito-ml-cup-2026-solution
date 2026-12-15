# Session 8 night, GPU 0 slot A (free after nn-83): nn-88 = the most complementary NN family so far — depth 4 + 3 with
# COUPLED fp16 SSL (the masked history also feeds the ranking path; nn-57 at w 1 added +0.0006 to the top group, the
# most of any student) — now at distillation weight 2 and 14 epochs, item tower 4× / 3, cross-head 2, seed 17.
# Ends ≈ 23:45 MSK.
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
.venv/bin/python -I scripts/train_nn.py $TRAIN --amp fp16 --ema 0.999 --distill runs/teacher2 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 14 --cross-layers 4 --hist-layers 3 --fp32-head --hist-mask 0.15 --mask-aux 1.0 --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --seed 17 --out runs/nn-88 > runs/nn-88.log 2>&1
echo NN88_DONE
