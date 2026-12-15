# Kaggle GPU (T4 x2) k02: ideas from ReST (arXiv 2609.01240) at the nn-09 budget (d128, 1 history layer, 4 epochs,
# EMA; nn-09 0.37942): GPU 0 deep supervision of the history branch (--seq-aux 0.1), GPU 1 gated attention.
set -euxo pipefail
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
COMMON="--epochs 4 --eval-every 8000 --hist-layers 1 --seed 2 --ema 0.999 --amp fp16 --prefetch --max-minutes 600"
mkdir -p /kaggle/working/runs
CUDA_VISIBLE_DEVICES=0 python scripts/train_nn.py $TRAIN $COMMON --seq-aux 0.1 --out /kaggle/working/runs/k02-seqaux > /kaggle/working/k02-seqaux.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python scripts/train_nn.py $TRAIN $COMMON --gated-attn --out /kaggle/working/runs/k02-gated > /kaggle/working/k02-gated.log 2>&1 &
wait
tail -n 3 /kaggle/working/k02-*.log
