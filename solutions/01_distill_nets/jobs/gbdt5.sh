# LightGBM without the popularity shortcut (pop_users/pop_hist) on 4 chunks (1.57M feeds).
set -x
mkdir -p runs
source scripts/remote_env.sh
export AVITO_THREADS=29
C="--train data/compact/train_000_063 --train data/compact/train_064_127 --train data/compact/train_128_191 --train data/compact/train_192_255"
.venv/bin/python -I scripts/train_lgb.py $C --extra c1 --drop leak_later --drop pop_users --drop pop_hist --out runs/lgb-c0123-nopop > runs/lgb-c0123-nopop.log 2>&1
echo GBDT5_DONE
