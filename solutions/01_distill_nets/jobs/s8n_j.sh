# Session 8 night, GPU 0 after NN-91 (idle window while nn-86 finishes on GPU 1): nn-93 = quality check of --fast: nn-60 recipe, same seed (nn-60 0.38893), 4 ep, --fast.
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0
until grep -q "^NN91_DONE" runs/s8n_h-job.log 2>/dev/null; do sleep 60; done
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
.venv/bin/python -I scripts/train_nn.py $TRAIN --amp fp16 --ema 0.999 --distill runs/teacher2 --distill-form softmax --eval-every 8000 --epochs 4 --hist-layers 1 --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --seed 2 --distill-weight 2.0 --fast --out runs/nn-93 > runs/nn-93.log 2>&1
echo NN93_DONE
