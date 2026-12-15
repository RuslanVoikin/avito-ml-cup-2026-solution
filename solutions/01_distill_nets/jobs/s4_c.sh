# Session 4, queue C (after queue A): training length is the big lever (8 epochs: 0.3812 at 136K/197K steps vs
# 0.3794 for 4 epochs) → 12 epochs of the same nn-09 config, then its pseudo-label fine-tune.
set -x
mkdir -p runs
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while ! grep -q "^NN20_DONE" runs/s4_a-job.log 2>/dev/null; do sleep 30; done
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
.venv/bin/python -I scripts/train_nn.py $TRAIN --epochs 12 --eval-every 8000 --hist-layers 1 --seed 2 --ema 0.999 --out runs/nn-23 > runs/nn-23.log 2>&1
echo NN23_DONE
while [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -lt 6000 ]; do sleep 60; done
.venv/bin/python -I scripts/finetune_val.py --teacher runs/blend-07 --epochs 2 --run runs/nn-23 --out runs/nn-23-ftpl > runs/nn-23-ftpl.log 2>&1
echo NN23FT_DONE
