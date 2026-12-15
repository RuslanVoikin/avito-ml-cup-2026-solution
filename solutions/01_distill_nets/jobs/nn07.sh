# After the nn05 batch: second seed of the nn-02 config (no history layer) for the ensemble.
set -x
mkdir -p runs
source scripts/remote_env.sh
while ! grep -q NN05_DONE runs/nn05-job.log 2>/dev/null; do sleep 30; done
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
.venv/bin/python -I scripts/train_nn.py $TRAIN --epochs 4 --eval-every 8000 --seed 1 --out runs/nn-07 > runs/nn-07.log 2>&1
echo NN07_DONE
