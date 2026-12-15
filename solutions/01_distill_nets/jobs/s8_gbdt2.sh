# Fix of jobs/s8_gbdt.sh: GBDT-B (chunk 1) picked up c1's leak_later column (112 features; r1-c0-c1 had 111 without
# it) → its chunk-0 out-of-fold scores revealed labels (train NDCG 0.499 vs teacher-2 0.415). Retrain with
# --drop leak_later and re-score chunk 0 (chunks 1-7 come from r1-c0-c1, which never had it).
set -x
source scripts/remote_env.sh
export AVITO_THREADS=8 POLARS_MAX_THREADS=8
nice -n 10 .venv/bin/python -I scripts/train_lgb.py --train data/compact/train_064_127 --extra c1 --drop leak_later --param num_threads=12 --out runs/r1-c1-c1-noleak > runs/r1-c1-c1-noleak.log 2>&1
nice -n 10 .venv/bin/python -I scripts/predict_lgb.py --run runs/r1-c1-c1-noleak --split data/compact/train_000_063 --out runs/gbdt-oof > runs/gbdt-oof2.log 2>&1
echo GBDT_OOF2_DONE
