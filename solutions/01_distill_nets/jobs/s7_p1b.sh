# Session 7 phase 1, slot B (4 epochs each, nn-09 config): self-supervised history with the category target
# (--hist-mask 0.15 --mask-aux 1.0 --mask-cat 0.5; k01 item-only SSL 0.38104 on T4), then the within-category
# auxiliary listwise loss (--cat-loss 0.3; vs nn-09).
set -x
mkdir -p runs
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "^BOOT_EXIT=" runs/build_all.log 2>/dev/null; do sleep 30; done
grep -q "^BOOT_EXIT=0" runs/build_all.log || exit 1
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
COMMON="--epochs 4 --eval-every 8000 --hist-layers 1 --seed 2 --ema 0.999"
.venv/bin/python -I scripts/train_nn.py $TRAIN $COMMON --hist-mask 0.15 --mask-aux 1.0 --mask-cat 0.5 --out runs/nn-35 > runs/nn-35.log 2>&1
echo NN35_DONE
.venv/bin/python -I scripts/train_nn.py $TRAIN $COMMON --cat-loss 0.3 --out runs/nn-36 > runs/nn-36.log 2>&1
echo NN36_DONE
