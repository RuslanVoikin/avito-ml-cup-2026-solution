# Session continuation: new information (v2 inputs) and a different loss (pointwise BCE), both with EMA.
# Same seed/config as nn-09 (hist 1, EMA 0.999, seed 2) so each differs from it in one thing only.
set -x
mkdir -p runs
source scripts/remote_env.sh
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
NN=".venv/bin/python -I scripts/train_nn.py $TRAIN --epochs 4 --eval-every 8000 --hist-layers 1 --seed 2 --ema 0.999"
$NN --v2 --out runs/nn-10 > runs/nn-10.log 2>&1
echo NN10_DONE
$NN --loss bce --out runs/nn-11 > runs/nn-11.log 2>&1
echo NN11_DONE
