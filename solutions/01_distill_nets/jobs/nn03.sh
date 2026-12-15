# NN run 3: 2-epoch runs comparable to nn-01 (0.3742)
#   nn-03a: + train-only leak bias;  nn-03b: + leak bias + collaborative inputs.
# Run from /workspace/avito: tmux new -d -s nn03 "bash jobs/nn03.sh > runs/nn03-job.log 2>&1"
set -x
mkdir -p runs
source scripts/remote_env.sh
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
NN=".venv/bin/python -I scripts/train_nn.py $TRAIN --epochs 2 --eval-every 8000"
$NN --leak-nuisance --out runs/nn-03a > runs/nn-03a.log 2>&1
$NN --leak-nuisance --collab --out runs/nn-03b > runs/nn-03b.log 2>&1
echo NN03_DONE
