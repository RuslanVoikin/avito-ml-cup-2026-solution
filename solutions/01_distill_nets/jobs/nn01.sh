# NN run 1: listwise ranker on the full train (8 chunks), 2 epochs, position bias on.
# Run from /workspace/avito: tmux new -d -s nn01 "bash jobs/nn01.sh > runs/nn01-job.log 2>&1"
set -x
mkdir -p runs
source scripts/remote_env.sh
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
.venv/bin/python -I scripts/train_nn.py $TRAIN --epochs 2 --eval-every 4000 --out runs/nn-01 > runs/nn-01.log 2>&1
echo NN01_DONE
