# Kaggle GPU (T4 x2) k07 at 4 epochs (nn-09 config: d128, 1 history layer, EMA, seed 2), both on top of the
# self-supervised history (--hist-mask 0.15 --mask-aux 1.0; k01 on the T4 in fp16: 0.38104 — on the 4090 in bf16 the
# SSL gain vanishes, so these SSL variants are tested here in fp16):
# GPU 0 + sequence-level contrastive SSL (--hist-cl 0.2, CL4SRec / DuoRec); GPU 1 + masked-event category target
# (--mask-cat 0.5).
set -euxo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
COMMON="--epochs 4 --eval-every 8000 --hist-layers 1 --seed 2 --ema 0.999 --amp fp16 --prefetch --max-minutes 600 --hist-mask 0.15 --mask-aux 1.0"
mkdir -p /kaggle/working/runs
CUDA_VISIBLE_DEVICES=0 python scripts/train_nn.py $TRAIN $COMMON --hist-cl 0.2 --out /kaggle/working/runs/k07-histcl > /kaggle/working/k07-histcl.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python scripts/train_nn.py $TRAIN $COMMON --mask-cat 0.5 --out /kaggle/working/runs/k07-maskcat > /kaggle/working/k07-maskcat.log 2>&1 &
wait
tail -n 3 /kaggle/working/k07-*.log
