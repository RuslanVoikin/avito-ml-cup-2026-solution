# Box 2, slot B after the chain (nn-40 interleave skipped by a pre-created out dir): nn-50 = nn-09 config + item MLP
# + DCN-v2 cross layers on the head input (--cross-head 2), fp16, 4 epochs (reference k05-itemmlp 0.38156).
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "^NN40_DONE" runs/s7_box2_b-job.log 2>/dev/null; do sleep 60; done
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
.venv/bin/python -I scripts/train_nn.py $TRAIN --epochs 4 --eval-every 8000 --hist-layers 1 --seed 2 --ema 0.999 --item-mlp --cross-head 2 --amp fp16 --out runs/nn-50 > runs/nn-50.log 2>&1
echo NN50_DONE
