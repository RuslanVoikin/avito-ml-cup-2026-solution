# Session 5, slot A: capacity at long training. d256 (8 heads: head dim 32 as in d128 / 4 heads), lr 5e-4,
# fp32 head, 8 epochs = the budget of nn-19 (d128, 0.38277) → direct comparison.
set -x
mkdir -p runs
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "^BOOT_EXIT=" runs/build_all.log 2>/dev/null; do sleep 30; done
grep -q "^BOOT_EXIT=0" runs/build_all.log || exit 1
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
.venv/bin/python -I scripts/train_nn.py $TRAIN --epochs 8 --eval-every 8000 --d 256 --heads 8 --lr 5e-4 --fp32-head --hist-layers 1 --seed 2 --ema 0.999 --out runs/nn-24 > runs/nn-24.log 2>&1
echo NN24_DONE
