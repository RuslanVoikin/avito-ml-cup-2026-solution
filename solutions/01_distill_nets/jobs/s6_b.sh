# Session 6, slot B: does depth keep paying? 4 cross + 3 history layers (nn-26 had 3 + 2: +0.0013 over 2 + 1 at 8
# epochs) + self-supervised history (--hist-mask 0.15 --mask-aux 1.0), 12 epochs, seed 3 (a diverse blend member
# either way). k02: gated attention and ReST seq-aux were neutral at 4 epochs.
set -x
mkdir -p runs
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "^BOOT_EXIT=" runs/build_all.log 2>/dev/null; do sleep 30; done
grep -q "^BOOT_EXIT=0" runs/build_all.log || exit 1
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
.venv/bin/python -I scripts/train_nn.py $TRAIN --epochs 12 --eval-every 8000 --cross-layers 4 --hist-layers 3 --fp32-head --hist-mask 0.15 --mask-aux 1.0 --seed 3 --ema 0.999 --out runs/nn-31 > runs/nn-31.log 2>&1
echo NN31_DONE
