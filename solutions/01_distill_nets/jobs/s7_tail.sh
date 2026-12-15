# Session 7, box 1 after the distillation students (nn-51 / nn-52): nn-09 config, fp16, 4 epochs, seed 2.
# nn-54 = item MLP alone: the same-platform reference (4090 fp16) for all item-MLP variants (k05-itemmlp 0.38156 was
# on the T4); nn-53 = item MLP + the user embedding as 4 key tokens (--user-tokens 4, OneTrans auto-split).
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "^NN52_DONE" runs/s7_distill-job.log 2>/dev/null; do sleep 60; done
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
COMMON="--epochs 4 --eval-every 8000 --hist-layers 1 --seed 2 --ema 0.999 --item-mlp --amp fp16"
.venv/bin/python -I scripts/train_nn.py $TRAIN $COMMON --out runs/nn-54 > runs/nn-54.log 2>&1 &
.venv/bin/python -I scripts/train_nn.py $TRAIN $COMMON --user-tokens 4 --out runs/nn-53 > runs/nn-53.log 2>&1 &
wait
echo NN53_DONE
echo NN54_DONE
