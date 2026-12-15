# Window popularity/exposure features (c2) for all splits, then LightGBM 393K + c1 + c2 vs r1-c0-c1 (0.3668).
set -x
mkdir -p runs
source scripts/remote_env.sh
export AVITO_THREADS=16 POLARS_MAX_THREADS=16
.venv/bin/python -I scripts/build_window.py > runs/build_window.log 2>&1
.venv/bin/python -I scripts/train_lgb.py --train data/compact/train_000_063 --extra c1 --extra c2 --drop leak_later --out runs/r2-c0-c1c2 > runs/r2-c0-c1c2.log 2>&1
echo C2_DONE
