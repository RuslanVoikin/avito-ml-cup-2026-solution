# Session 5, slot D (right after the width runs): wider models fit train as well as d128 but generalize worse
# (nn-24 / nn-25 −0.001) → regularization: nn-19 (d128, 8 epochs) with dropout 0.2 instead of 0.1.
set -x
mkdir -p runs
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
.venv/bin/python -I scripts/train_nn.py $TRAIN --epochs 8 --eval-every 8000 --hist-layers 1 --dropout 0.2 --seed 2 --ema 0.999 --out runs/nn-27 > runs/nn-27.log 2>&1
echo NN27_DONE
