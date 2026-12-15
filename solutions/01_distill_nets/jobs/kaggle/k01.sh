# Kaggle GPU (T4 x2) k01: history masking at the nn-09 budget (d128, 1 history layer, 4 epochs, EMA; nn-09 0.37942):
# GPU 0 masking 15% of the history events only (augmentation), GPU 1 the same + masked-item InfoNCE (weight 1).
set -euxo pipefail
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
COMMON="--epochs 4 --eval-every 8000 --hist-layers 1 --seed 2 --ema 0.999 --amp fp16 --prefetch --max-minutes 600 --hist-mask 0.15"
mkdir -p /kaggle/working/runs
CUDA_VISIBLE_DEVICES=0 python scripts/train_nn.py $TRAIN $COMMON --out /kaggle/working/runs/k01-mask > /kaggle/working/k01-mask.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python scripts/train_nn.py $TRAIN $COMMON --mask-aux 1.0 --out /kaggle/working/runs/k01-maskaux > /kaggle/working/k01-maskaux.log 2>&1 &
wait
tail -n 3 /kaggle/working/k01-*.log
