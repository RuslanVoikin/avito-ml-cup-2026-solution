# CPU session 2: GBDTs on 4 chunks for blends — binary objective with leak nuisance, lambdarank without it.
set -x
mkdir -p runs
source scripts/remote_env.sh
export AVITO_THREADS=29
C="--train data/compact/train_000_063 --train data/compact/train_064_127 --train data/compact/train_128_191 --train data/compact/train_192_255"
T=".venv/bin/python -I scripts/train_lgb.py $C --extra c1"
$T --nuisance leak_later --objective binary --out runs/lgb-c0123-c1n-bin > runs/lgb-c0123-c1n-bin.log 2>&1
$T --drop leak_later --out runs/lgb-c0123-c1 > runs/lgb-c0123-c1.log 2>&1
echo GBDT2_DONE
