# Kaggle GPU (T4 x2) k06, 12 epochs (the main candidates; the vast.ai box of session 6 had broken networking):
# GPU 0 nn-30: depth 3 cross + 2 history layers (nn-26: +0.0013 at 8 epochs) + self-supervised history
#   (--hist-mask 0.15 --mask-aux 1.0; k01: +0.0016 at 4 epochs);
# GPU 1 nn-31: depth 4 + 3 with the same, seed 3 (does depth keep paying?). --max-minutes guards the 12 h limit.
set -euxo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
COMMON="--epochs 12 --eval-every 8000 --fp32-head --hist-mask 0.15 --mask-aux 1.0 --ema 0.999 --amp fp16 --prefetch --max-minutes 680"
mkdir -p /kaggle/working/runs
CUDA_VISIBLE_DEVICES=0 python scripts/train_nn.py $TRAIN $COMMON --cross-layers 3 --hist-layers 2 --seed 2 --out /kaggle/working/runs/nn-30 > /kaggle/working/nn-30.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python scripts/train_nn.py $TRAIN $COMMON --cross-layers 4 --hist-layers 3 --seed 3 --out /kaggle/working/runs/nn-31 > /kaggle/working/nn-31.log 2>&1 &
wait
tail -n 3 /kaggle/working/nn-3*.log
