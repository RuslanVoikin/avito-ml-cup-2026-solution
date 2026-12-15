# Session 7 phase 2, slot B continued (after nn-40): nn-42 = nn-09 config + item MLP + a 2-layer MLP for the user
# embedding (--user-mlp), 4 epochs, seed 2 (reference: k05-itemmlp 0.38156 on the T4; the nn-09 config agreed across
# platforms: 0.37942 on the 4090 vs 0.37939 on the T4).
set -x
mkdir -p runs
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "^NN40_DONE" runs/s7_d-job.log 2>/dev/null; do sleep 60; done
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
.venv/bin/python -I scripts/train_nn.py $TRAIN --epochs 4 --eval-every 8000 --hist-layers 1 --seed 2 --ema 0.999 --item-mlp --user-mlp --out runs/nn-42 > runs/nn-42.log 2>&1
echo NN42_DONE
