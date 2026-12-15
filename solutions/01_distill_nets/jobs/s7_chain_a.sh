# Session 7 phase 2, slot A after nn-32 (replaces s7_e.sh / s7_g.sh): 4-epoch tests, nn-09 config, seed 2.
# nn-43 item MLP over [vector, category embedding] (fp16 like its reference k05-itemmlp 0.38156), then nn-41
# co-attention, then nn-40 interleaved blocks (both bf16 like their reference nn-09 0.37942).
set -x
mkdir -p runs
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "^NN32_DONE" runs/s7_a-job.log 2>/dev/null; do sleep 60; done
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
COMMON="--epochs 4 --eval-every 8000 --hist-layers 1 --seed 2 --ema 0.999"
.venv/bin/python -I scripts/train_nn.py $TRAIN $COMMON --item-mlp-cat --amp fp16 --out runs/nn-43 > runs/nn-43.log 2>&1
echo NN43_DONE
.venv/bin/python -I scripts/train_nn.py $TRAIN $COMMON --co-attn --out runs/nn-41 > runs/nn-41.log 2>&1
echo NN41_DONE
.venv/bin/python -I scripts/train_nn.py $TRAIN $COMMON --interleave --out runs/nn-40 > runs/nn-40.log 2>&1
echo NN40_DONE
