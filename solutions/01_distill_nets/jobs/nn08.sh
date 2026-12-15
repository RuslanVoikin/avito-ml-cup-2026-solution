# After nn-07: deeper candidate context (4 self-attention layers, d128, 1 history layer), lr 7e-4.
# RecSys Challenge 2024 winners: 8-layer 128d transformer over impression candidates was the best single model.
set -x
mkdir -p runs
source scripts/remote_env.sh
while ! grep -q NN07_DONE runs/nn07-job.log 2>/dev/null; do sleep 30; done
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
.venv/bin/python -I scripts/train_nn.py $TRAIN --epochs 4 --eval-every 8000 --self-layers 4 --hist-layers 1 --lr 7e-4 --out runs/nn-08 > runs/nn-08.log 2>&1
echo NN08_DONE
