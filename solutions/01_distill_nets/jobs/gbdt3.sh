# LightGBM on the full train (8 chunks, 3.15M feeds), c1, no nuisance — GBDT kept improving with data.
set -x
mkdir -p runs
source scripts/remote_env.sh
export AVITO_THREADS=29
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
.venv/bin/python -I scripts/train_lgb.py $TRAIN --extra c1 --drop leak_later --out runs/lgb-all-c1 > runs/lgb-all-c1.log 2>&1
echo GBDT3_DONE
