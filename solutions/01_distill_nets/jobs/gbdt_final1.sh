# GBDT for blends: 4 train chunks (1.57M feeds), collab c1, leak_later as train-only nuisance.
# Starts after batch r1 (waits for its DONE marker).
set -x
mkdir -p runs
source scripts/remote_env.sh
export AVITO_THREADS=30
while ! grep -q R1_DONE runs/r1.log 2>/dev/null; do sleep 30; done
C="--train data/compact/train_000_063 --train data/compact/train_064_127 --train data/compact/train_128_191 --train data/compact/train_192_255"
.venv/bin/python -I scripts/train_lgb.py $C --extra c1 --nuisance leak_later --out runs/lgb-c0123-c1n > runs/lgb-c0123-c1n.log 2>&1
echo GBDT_FINAL1_DONE
