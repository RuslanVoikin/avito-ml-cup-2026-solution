# Session 7 phase 2, slot A continued (after nn-32): nn-41 = nn-09 config with a co-attention block (--co-attn: the
# history, with null and user tokens, attends once to the feed's candidates before the candidates read it), 4 epochs,
# seed 2 (reference: k02-gated 0.37939 / nn-09 fp32 0.37942).
set -x
mkdir -p runs
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "^NN32_DONE" runs/s7_a-job.log 2>/dev/null; do sleep 60; done
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
.venv/bin/python -I scripts/train_nn.py $TRAIN --epochs 4 --eval-every 8000 --hist-layers 1 --seed 2 --ema 0.999 --co-attn --out runs/nn-41 > runs/nn-41.log 2>&1
echo NN41_DONE
