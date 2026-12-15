# Session 5, slot C (after nn-24): the depth axis at the nn-19 budget: d128 with 3 cross + 2 history layers
# (vs 2 + 1), lr 1e-3, fp32 head, 8 epochs. Complements the width runs nn-24 (d256) / nn-25 (d192).
set -x
mkdir -p runs
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "^NN24_DONE" runs/s5_a-job.log 2>/dev/null; do sleep 60; done
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
.venv/bin/python -I scripts/train_nn.py $TRAIN --epochs 8 --eval-every 8000 --cross-layers 3 --hist-layers 2 --fp32-head --seed 2 --ema 0.999 --out runs/nn-26 > runs/nn-26.log 2>&1
echo NN26_DONE
