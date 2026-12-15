# Session 7 phase 2, slot B (after nn-36): does training length keep paying once the history branch is deep and
# self-supervised? nn-38 = nn-30's config (depth 3 cross + 2 history layers, fp32 head, --hist-mask 0.15
# --mask-aux 1.0) + the item MLP (k05: +0.0022 at 4 epochs) for 16 epochs, seed 4 (nn-32: the same for 12 epochs, seed 5).
# fp16 autocast (with loss scaling) instead of bf16: SSL runs on the 4090 trail the T4 fp16 ones by ~0.0005 (nn-39 vs k01).
set -x
mkdir -p runs
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# (restarted by hand at once: phase 1 is over)
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
.venv/bin/python -I scripts/train_nn.py $TRAIN --epochs 16 --eval-every 8000 --cross-layers 3 --hist-layers 2 --fp32-head --hist-mask 0.15 --mask-aux 1.0 --item-mlp --amp fp16 --seed 4 --ema 0.999 --out runs/nn-38 > runs/nn-38.log 2>&1
echo NN38_DONE
