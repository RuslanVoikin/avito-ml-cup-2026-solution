# Session 7, slot A (replaces the rest of s7_p1d.sh): nn-46 = clean self-supervised history in fp16 autocast on the
# 4090 (nn-39, the same in bf16 with the fp32 InfoNCE fix: 0.37963 ≈ no-SSL 0.37942, while k01 on the T4 in fp16 got
# 0.38104) → is the SSL gain a precision effect? nn-37 (hist-cl in bf16) is skipped: its reference would be broken.
# Writes NN37_DONE at the end (the trigger nn-32 waits for).
set -x
mkdir -p runs
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
COMMON="--epochs 4 --eval-every 8000 --hist-layers 1 --seed 2 --ema 0.999"
.venv/bin/python -I scripts/train_nn.py $TRAIN $COMMON --hist-mask 0.15 --mask-aux 1.0 --amp fp16 --out runs/nn-46 > runs/nn-46.log 2>&1
echo NN46_DONE
echo NN37_DONE
