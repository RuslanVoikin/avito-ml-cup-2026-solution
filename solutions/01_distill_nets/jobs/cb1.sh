# CatBoost YetiRank (GPU) on 2 chunks (786K feeds), c1 without leak/popularity; after nn-12 and its fine-tune.
set -x
mkdir -p runs
source scripts/remote_env.sh
while ! grep -q "^NN12FT_DONE" runs/nn12-job.log 2>/dev/null; do sleep 30; done
.venv/bin/python -I scripts/train_catboost.py --train data/compact/train_000_063 --train data/compact/train_064_127 \
    --extra c1 --drop leak_later --drop pop_users --drop pop_hist --out runs/cb-c01-nopop > runs/cb-c01-nopop.log 2>&1
echo CB1_DONE
