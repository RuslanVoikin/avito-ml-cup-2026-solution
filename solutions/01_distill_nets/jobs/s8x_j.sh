# Session 8 tail: nn-83 = the nn-60 recipe + semantic ids (--sid data/sid_1024x1024.npz: residual k-means 1024 × 1024
# codebooks on train16 item vectors; Singh et al. RecSys 2024), paired with nn-60. GPU 0 after nn-76.
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0
until grep -q "^NN76_DONE" runs/s8x_c-job.log 2>/dev/null && [ -s data/sid_1024x1024.npz ]; do sleep 60; done
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
.venv/bin/python -I scripts/train_nn.py $TRAIN --amp fp16 --ema 0.999 --distill runs/teacher2 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 4 --hist-layers 1 --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --sid data/sid_1024x1024.npz --seed 2 --out runs/nn-83 > runs/nn-83.log 2>&1
echo NN83_DONE
