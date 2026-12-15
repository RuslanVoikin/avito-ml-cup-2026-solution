# Kaggle GPU (T4 x2) k05 at 4 epochs (nn-09 config: d128, 1 history layer, EMA, seed 2; nn-09 0.37942):
# GPU 0 a 2-layer MLP item tower (depth in the item representation; depth in the history branch paid +0.0013);
# GPU 1 learning rate 2e-3 instead of 1e-3 (the lr was never tuned).
set -euxo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
COMMON="--epochs 4 --eval-every 8000 --hist-layers 1 --seed 2 --ema 0.999 --amp fp16 --prefetch --max-minutes 600"
mkdir -p /kaggle/working/runs
CUDA_VISIBLE_DEVICES=0 python scripts/train_nn.py $TRAIN $COMMON --item-mlp --out /kaggle/working/runs/k05-itemmlp > /kaggle/working/k05-itemmlp.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python scripts/train_nn.py $TRAIN $COMMON --lr 2e-3 --out /kaggle/working/runs/k05-lr2 > /kaggle/working/k05-lr2.log 2>&1 &
wait
tail -n 3 /kaggle/working/k05-*.log
