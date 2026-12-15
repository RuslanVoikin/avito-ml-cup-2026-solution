# Session 7 phase 2, slot A continued (after nn-41): nn-43 = nn-09 config with a category-conditioned item MLP
# (--item-mlp-cat: MLP over [vector, 32-d category embedding]), 4 epochs, seed 2 (reference: k05-itemmlp 0.38156).
set -x
mkdir -p runs
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "^NN41_DONE" runs/s7_e-job.log 2>/dev/null; do sleep 60; done
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
.venv/bin/python -I scripts/train_nn.py $TRAIN --epochs 4 --eval-every 8000 --hist-layers 1 --seed 2 --ema 0.999 --item-mlp-cat --out runs/nn-43 > runs/nn-43.log 2>&1
echo NN43_DONE
