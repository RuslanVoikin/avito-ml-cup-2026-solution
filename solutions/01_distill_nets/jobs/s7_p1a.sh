# Session 7 phase 1, slot A (4 epochs each, nn-09 config: d128, 1 history layer, EMA, seed 2; nn-09 0.37942 on the
# 4090): K-NRM kernel pooling (--knrm), then near-duplicate counts by event type / source (--dup-types).
set -x
mkdir -p runs
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "^BOOT_EXIT=" runs/build_all.log 2>/dev/null; do sleep 30; done
grep -q "^BOOT_EXIT=0" runs/build_all.log || exit 1
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
COMMON="--epochs 4 --eval-every 8000 --hist-layers 1 --seed 2 --ema 0.999"
.venv/bin/python -I scripts/train_nn.py $TRAIN $COMMON --knrm --out runs/nn-33 > runs/nn-33.log 2>&1
echo NN33_DONE
.venv/bin/python -I scripts/train_nn.py $TRAIN $COMMON --dup-types --out runs/nn-34 > runs/nn-34.log 2>&1
echo NN34_DONE
