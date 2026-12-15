# Session 6 (vast.ai 4090, budget ~3.5 h), slot A: the main candidate = depth (nn-26: 3 cross + 2 history layers,
# fp32 head; +0.0013 at 8 epochs) + self-supervised history (k01: --hist-mask 0.15 --mask-aux 1.0; +0.0016 at
# 4 epochs), 12 epochs (training length: 8 → 12 epochs +0.0008 for d128).
set -x
mkdir -p runs
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "^BOOT_EXIT=" runs/build_all.log 2>/dev/null; do sleep 30; done
grep -q "^BOOT_EXIT=0" runs/build_all.log || exit 1
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
.venv/bin/python -I scripts/train_nn.py $TRAIN --epochs 12 --eval-every 8000 --cross-layers 3 --hist-layers 2 --fp32-head --hist-mask 0.15 --mask-aux 1.0 --seed 2 --ema 0.999 --out runs/nn-30 > runs/nn-30.log 2>&1
echo NN30_DONE
