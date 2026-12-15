# Session 8 night, GPU 0 slot B (free after nn-84): nn-87 = depth 3 + 2, fp32 head, decoupled fp16 SSL, item tower
# 4× / 3, cross-head 2, teacher-2 at weight 2, recency-weighted train feeds (--recency-halflife 7: the newest train day
# weighs ≈ 3.6× the oldest), 14 epochs, seed 16 — a third depth plus a recency view for the blend. Ends ≈ 01:30 MSK.
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
.venv/bin/python -I scripts/train_nn.py $TRAIN --amp fp16 --ema 0.999 --distill runs/teacher2 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 14 --cross-layers 3 --hist-layers 2 --fp32-head --hist-mask 0.15 --mask-aux 1.0 --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --recency-halflife 7 --seed 16 --out runs/nn-87 > runs/nn-87.log 2>&1
echo NN87_DONE
