# Session 7, second box (Estonia, offer 40746245), slot A: 4-epoch tests, nn-09 config, seed 2. Item-tower
# variants in fp16 (reference k05-itemmlp 0.38156 on the T4 in fp16): nn-44 + periodic numeric embeddings, nn-42
# + user MLP, nn-45 + user x candidate product; then nn-41 co-attention in bf16 (reference nn-09 0.37942).
set -x
mkdir -p runs
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "^BOOT_EXIT=" runs/build_all.log 2>/dev/null; do sleep 30; done
grep -q "^BOOT_EXIT=0" runs/build_all.log || exit 1
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
COMMON="--epochs 4 --eval-every 8000 --hist-layers 1 --seed 2 --ema 0.999"
.venv/bin/python -I scripts/train_nn.py $TRAIN $COMMON --item-mlp --num-emb 16 --amp fp16 --out runs/nn-44 > runs/nn-44.log 2>&1
echo NN44_DONE
.venv/bin/python -I scripts/train_nn.py $TRAIN $COMMON --item-mlp --user-mlp --amp fp16 --out runs/nn-42 > runs/nn-42.log 2>&1
echo NN42_DONE
.venv/bin/python -I scripts/train_nn.py $TRAIN $COMMON --item-mlp --uv-prod --amp fp16 --out runs/nn-45 > runs/nn-45.log 2>&1
echo NN45_DONE
.venv/bin/python -I scripts/train_nn.py $TRAIN $COMMON --co-attn --out runs/nn-41 > runs/nn-41.log 2>&1
echo NN41_DONE
