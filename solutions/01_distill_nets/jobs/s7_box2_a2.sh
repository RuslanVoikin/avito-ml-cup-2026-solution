# Box 2, slot A after the chain (nn-41 co-attn skipped by a pre-created out dir): nn-49 = nn-09 config + a deeper and
# wider item tower (--item-mlp --item-hidden 4 --item-layers 3), fp16, 4 epochs (reference k05-itemmlp 0.38156).
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "^NN41_DONE" runs/s7_box2_a-job.log 2>/dev/null; do sleep 60; done
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
.venv/bin/python -I scripts/train_nn.py $TRAIN --epochs 4 --eval-every 8000 --hist-layers 1 --seed 2 --ema 0.999 --item-mlp --item-hidden 4 --item-layers 3 --amp fp16 --out runs/nn-49 > runs/nn-49.log 2>&1
echo NN49_DONE
