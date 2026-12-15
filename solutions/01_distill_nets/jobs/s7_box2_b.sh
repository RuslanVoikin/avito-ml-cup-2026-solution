# Session 7, second box (Estonia, offer 40746245), slot B: 4-epoch tests, nn-09 config, seed 2, fp16 unless noted.
# nn-47 item MLP + self-supervised history (do the two winners add up? k05-itemmlp 0.38156, k01 SSL 0.38104),
# nn-48 SSL with recency-weighted InfoNCE (--mask-recency 30; reference nn-46 = SSL fp16 on the 4090),
# nn-43 category-conditioned item MLP (reference k05-itemmlp), then nn-40 interleaved blocks in bf16 (reference nn-09).
set -x
mkdir -p runs
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "^BOOT_EXIT=" runs/build_all.log 2>/dev/null; do sleep 30; done
grep -q "^BOOT_EXIT=0" runs/build_all.log || exit 1
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
COMMON="--epochs 4 --eval-every 8000 --hist-layers 1 --seed 2 --ema 0.999"
SSL="--hist-mask 0.15 --mask-aux 1.0"
.venv/bin/python -I scripts/train_nn.py $TRAIN $COMMON $SSL --item-mlp --amp fp16 --out runs/nn-47 > runs/nn-47.log 2>&1
echo NN47_DONE
.venv/bin/python -I scripts/train_nn.py $TRAIN $COMMON $SSL --mask-recency 30 --amp fp16 --out runs/nn-48 > runs/nn-48.log 2>&1
echo NN48_DONE
.venv/bin/python -I scripts/train_nn.py $TRAIN $COMMON --item-mlp-cat --amp fp16 --out runs/nn-43 > runs/nn-43.log 2>&1
echo NN43_DONE
.venv/bin/python -I scripts/train_nn.py $TRAIN $COMMON --interleave --out runs/nn-40 > runs/nn-40.log 2>&1
echo NN40_DONE
