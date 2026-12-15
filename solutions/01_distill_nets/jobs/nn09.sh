# After nn-08: nn-04 config (1 history layer), seed 2, with EMA(0.999) of the weights.
set -x
mkdir -p runs
source scripts/remote_env.sh
while ! grep -q NN08_DONE runs/nn08-job.log 2>/dev/null; do sleep 30; done
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
.venv/bin/python -I scripts/train_nn.py $TRAIN --epochs 4 --eval-every 8000 --hist-layers 1 --seed 2 --ema 0.999 --out runs/nn-09 > runs/nn-09.log 2>&1
echo NN09_DONE
