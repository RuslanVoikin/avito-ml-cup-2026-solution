# Kaggle GPU (T4 x2) k03: the learned train-only position bias of nn-23 is flat after position 4 (×0.6 from 4 to
# 200) while the train click rate falls 6× → the relevance part may imitate the production order. Fix the bias at
# gamma * log(click rate(pos) / click rate(0)) instead: GPU 0 gamma 0.5, GPU 1 gamma 1 (nn-09 config, 4 epochs;
# nn-09 0.37942).
set -euxo pipefail
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
COMMON="--epochs 4 --eval-every 8000 --hist-layers 1 --seed 2 --ema 0.999 --amp fp16 --prefetch --max-minutes 600"
mkdir -p /kaggle/working/runs
CUDA_VISIBLE_DEVICES=0 python scripts/train_nn.py $TRAIN $COMMON --pos-prior 0.5 --out /kaggle/working/runs/k03-prior05 > /kaggle/working/k03-prior05.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python scripts/train_nn.py $TRAIN $COMMON --pos-prior 1.0 --out /kaggle/working/runs/k03-prior10 > /kaggle/working/k03-prior10.log 2>&1 &
wait
tail -n 3 /kaggle/working/k03-*.log
