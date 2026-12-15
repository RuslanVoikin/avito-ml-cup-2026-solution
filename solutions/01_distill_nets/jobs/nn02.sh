# NN run 2: same ranker as nn-01, 4 epochs (nn-01 was still improving at the end of epoch 2).
# Run from /workspace/avito: tmux new -d -s nn02 "bash jobs/nn02.sh > runs/nn02-job.log 2>&1"
set -x
mkdir -p runs
source scripts/remote_env.sh
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
.venv/bin/python -I scripts/train_nn.py $TRAIN --epochs 4 --eval-every 8000 --out runs/nn-02 > runs/nn-02.log 2>&1
echo NN02_DONE
