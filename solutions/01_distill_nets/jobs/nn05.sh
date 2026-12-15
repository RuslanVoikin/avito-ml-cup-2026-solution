# GPU session 2: bigger ranker (d256, 3 cross, 2 self, 1 history layer) and a second seed of nn-04.
set -x
mkdir -p runs
source scripts/remote_env.sh
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
NN=".venv/bin/python -I scripts/train_nn.py $TRAIN --epochs 4 --eval-every 8000"
$NN --d 256 --cross-layers 3 --self-layers 2 --hist-layers 1 --out runs/nn-05 > runs/nn-05.log 2>&1
$NN --hist-layers 1 --seed 1 --out runs/nn-06 > runs/nn-06.log 2>&1
echo NN05_DONE
