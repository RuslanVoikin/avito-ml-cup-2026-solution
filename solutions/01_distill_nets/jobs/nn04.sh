# NN run 4: nn-02 config (4 epochs, no leak, no collab) + 1 history self-attention layer.
# Starts after the nn03 batch (waits for its DONE marker).
set -x
mkdir -p runs
source scripts/remote_env.sh
while ! grep -q NN03_DONE runs/nn03-job.log 2>/dev/null; do sleep 30; done
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
.venv/bin/python -I scripts/train_nn.py $TRAIN --epochs 4 --eval-every 8000 --hist-layers 1 --out runs/nn-04 > runs/nn-04.log 2>&1
echo NN04_DONE
