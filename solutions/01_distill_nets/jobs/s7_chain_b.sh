# Session 7 phase 2, slot B after nn-38 (replaces s7_d.sh / s7_f.sh): 4-epoch tests, nn-09 config, seed 2.
# nn-44 item MLP + periodic numeric embeddings (--num-emb 16), nn-42 item MLP + user MLP, nn-45 item MLP + the
# user x candidate product (--uv-prod); all fp16 like their reference k05-itemmlp 0.38156.
set -x
mkdir -p runs
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "^NN38_DONE" runs/s7_c-job.log 2>/dev/null; do sleep 60; done
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
COMMON="--epochs 4 --eval-every 8000 --hist-layers 1 --seed 2 --ema 0.999"
.venv/bin/python -I scripts/train_nn.py $TRAIN $COMMON --item-mlp --num-emb 16 --amp fp16 --out runs/nn-44 > runs/nn-44.log 2>&1
echo NN44_DONE
.venv/bin/python -I scripts/train_nn.py $TRAIN $COMMON --item-mlp --user-mlp --amp fp16 --out runs/nn-42 > runs/nn-42.log 2>&1
echo NN42_DONE
.venv/bin/python -I scripts/train_nn.py $TRAIN $COMMON --item-mlp --uv-prod --amp fp16 --out runs/nn-45 > runs/nn-45.log 2>&1
echo NN45_DONE
