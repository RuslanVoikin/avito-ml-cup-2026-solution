# Session 5, slot E (after nn-26 and nn-27, ~45 min, both at once): best practices from impression rankers at the
# nn-09 budget (d128, 1 history layer, 4 epochs, EMA, seed 2; nn-09 0.37942):
# nn-28 contextual normalization (numeric inputs also as within-feed z-scores),
# nn-29 softmax CE per positive against negatives only (the other positives leave the denominator).
set -x
mkdir -p runs
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "^NN26_DONE" runs/s5_c-job.log 2>/dev/null && grep -q "^NN27_DONE" runs/s5_d-job.log 2>/dev/null; do sleep 30; done
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
COMMON="--epochs 4 --eval-every 8000 --hist-layers 1 --seed 2 --ema 0.999"
.venv/bin/python -I scripts/train_nn.py $TRAIN $COMMON --ctx-norm --out runs/nn-28 > runs/nn-28.log 2>&1 &
.venv/bin/python -I scripts/train_nn.py $TRAIN $COMMON --loss excl --out runs/nn-29 > runs/nn-29.log 2>&1 &
wait
echo S5E_DONE
