# Kaggle GPU (T4 x2) step speed (chunk load and step times are logged separately per chunk):
# two train chunks (~6.2K steps), d128 on GPU 0 and d256 on GPU 1 side by side, eval every 1000 steps.
set -euxo pipefail
# no staging: the inputs read at 100-200 MB/s, local disk ~230 MB/s
TRAIN="--train data/compact/train_000_063 --train data/compact/train_064_127"
COMMON="--epochs 1 --eval-every 1000 --hist-layers 1 --seed 2 --ema 0.999 --amp fp16 --max-minutes 25"
mkdir -p /kaggle/working/runs
CUDA_VISIBLE_DEVICES=0 python scripts/train_nn.py $TRAIN $COMMON --out /kaggle/working/runs/k-speed2-d128 > /kaggle/working/k-speed2-d128.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python scripts/train_nn.py $TRAIN $COMMON --d 256 --heads 8 --lr 5e-4 --fp32-head --out /kaggle/working/runs/k-speed2-d256 > /kaggle/working/k-speed2-d256.log 2>&1 &
wait
tail -n 4 /kaggle/working/k-speed2-*.log
