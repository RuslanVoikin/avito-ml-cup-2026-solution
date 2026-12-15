# Kaggle GPU (T4 x2) speed and fp16 check: one train day (2026-09-06, ~10% of the feeds), one pass,
# d128 on GPU 0 and d256 on GPU 1 side by side; chunk loading from the input mounts is part of the time.
set -euxo pipefail
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
COMMON="--since 2026-09-06 --until 2026-09-07 --epochs 1 --eval-every 500 --hist-layers 1 --seed 2 --ema 0.999 --amp fp16 --max-minutes 40"
mkdir -p /kaggle/working/runs
CUDA_VISIBLE_DEVICES=0 python scripts/train_nn.py $TRAIN $COMMON --out /kaggle/working/runs/k-speed-d128 > /kaggle/working/k-speed-d128.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python scripts/train_nn.py $TRAIN $COMMON --d 256 --heads 8 --lr 5e-4 --fp32-head --out /kaggle/working/runs/k-speed-d256 > /kaggle/working/k-speed-d256.log 2>&1 &
wait
tail -n 4 /kaggle/working/k-speed-*.log
nvidia-smi
