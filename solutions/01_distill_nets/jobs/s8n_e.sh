# Session 8 night, GPU 0 after nn-87: new training signal --match-aux 0.1 (in-batch user <-> positive-item InfoNCE,
# AT4CTR-style match task for sparse positives) on the nn-60 recipe (small, w 2, 4 ep, seed 2) -> paired with nn-60 (0.38893).
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0
until grep -q "^NN87_DONE" runs/s8n_c-job.log 2>/dev/null; do sleep 60; done
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
.venv/bin/python -I scripts/train_nn.py $TRAIN --amp fp16 --ema 0.999 --distill runs/teacher2 --distill-form softmax --eval-every 8000 --epochs 4 --hist-layers 1 --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --seed 2 --distill-weight 2.0 --match-aux 0.1 --out runs/nn-89 > runs/nn-89.log 2>&1
echo NN89_DONE
