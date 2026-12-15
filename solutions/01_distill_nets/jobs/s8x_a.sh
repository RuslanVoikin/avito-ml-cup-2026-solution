# Session 8 extension, GPU 1 slot B (free since nn-69): nn-74 = the nn-58 recipe (2 + 1, item tower 4× / 3,
# cross-head 2, teacher-2) at distillation weight 2 for 20 epochs (nn-58: weight 1, 12 ep, 0.38994), seed 12.
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=1
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
.venv/bin/python -I scripts/train_nn.py $TRAIN --amp fp16 --ema 0.999 --distill runs/teacher2 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 20 --hist-layers 1 --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --seed 12 --out runs/nn-74 > runs/nn-74.log 2>&1
echo NN74_DONE
