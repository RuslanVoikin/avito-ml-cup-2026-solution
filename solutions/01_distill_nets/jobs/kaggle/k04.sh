# Kaggle GPU (T4 x2) k04 at 4 epochs (nn-09 config: d128, 1 history layer, EMA, seed 2; nn-09 0.37942):
# GPU 0 kernel pooling of candidate-history similarities (K-NRM: 9 kernels x 4 recency windows + same-category
# counts) — aimed at the bottleneck (choosing among similar candidates); GPU 1 stronger self-supervised history:
# mask 25% of the events, InfoNCE weight 2 (k01: 15% / weight 1 = 0.38104).
set -euxo pipefail
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
COMMON="--epochs 4 --eval-every 8000 --hist-layers 1 --seed 2 --ema 0.999 --amp fp16 --prefetch --max-minutes 600"
mkdir -p /kaggle/working/runs
CUDA_VISIBLE_DEVICES=0 python scripts/train_nn.py $TRAIN $COMMON --knrm --out /kaggle/working/runs/k04-knrm > /kaggle/working/k04-knrm.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python scripts/train_nn.py $TRAIN $COMMON --hist-mask 0.25 --mask-aux 2.0 --out /kaggle/working/runs/k04-mask25 > /kaggle/working/k04-mask25.log 2>&1 &
wait
tail -n 3 /kaggle/working/k04-*.log
