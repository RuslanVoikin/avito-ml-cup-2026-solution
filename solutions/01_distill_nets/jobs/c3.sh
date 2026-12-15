# Density-matched window popularity (c3), then LightGBM 393K: c1 without the old pop_* + c3 (vs nopop 0.3712).
set -x
mkdir -p runs
source scripts/remote_env.sh
export AVITO_THREADS=12 POLARS_MAX_THREADS=12
.venv/bin/python -I scripts/build_popularity.py > runs/build_popularity.log 2>&1
echo C3_BUILT
.venv/bin/python -I scripts/train_lgb.py --train data/compact/train_000_063 --extra c1 --extra c3 \
    --drop leak_later --drop pop_users --drop pop_hist --out runs/r5-c0-c1c3 > runs/r5-c0-c1c3.log 2>&1
echo C3_DONE
