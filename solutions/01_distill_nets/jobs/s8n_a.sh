# Session 8 night (≈ 10 h): nn-85 = the small student at width 192 for 24 epochs
# (nn-74: d 128, 20 ep, w 2 = 0.39096, the best single; d 192 gave +0.0007 at 4 ep), teacher-2, w 2, seed 14.
# GPU 1 after nn-78.
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=1
until grep -q "^NN78_DONE" runs/s8x_e-job.log 2>/dev/null; do sleep 60; done
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
.venv/bin/python -I scripts/train_nn.py $TRAIN --amp fp16 --ema 0.999 --distill runs/teacher2 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 24 --hist-layers 1 --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --d 192 --seed 14 --out runs/nn-85 > runs/nn-85.log 2>&1
echo NN85_DONE
