# Session 4, GPU queue A: examination modelling, capacity, early fusion — one change each vs nn-09
# (hist 1, EMA 0.999, seed 2). Val/test are scored in fp32 now (bf16 logits tied in ~75% of feeds and
# hid the true differences: seed spread in fp32 is ~0.0001), so compare against runs/nn-09-fp32 (0.37942).
# Position is nearly independent of our features (category blender): the contextual tower goes first
# without observation dropout; dropout is the last, optional run.
set -x
mkdir -p runs
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
NN=".venv/bin/python -I scripts/train_nn.py $TRAIN --epochs 4 --eval-every 8000 --hist-layers 1 --seed 2 --ema 0.999"
$NN --pos-context --out runs/nn-14 > runs/nn-14.log 2>&1
echo NN14_DONE
# Deep (nn-08 was "−0.004" in bf16 but its logit offset had drifted: only ~−0.001 in fp32 at 48K steps).
$NN --self-layers 4 --lr 7e-4 --fp32-head --patience 3 --out runs/nn-21 > runs/nn-21.log 2>&1
echo NN21_DONE
$NN --sim-bias --out runs/nn-16 > runs/nn-16.log 2>&1
echo NN16_DONE
$NN --time-context --out runs/nn-18 > runs/nn-18.log 2>&1
echo NN18_DONE
$NN --pos-context --obs-dropout 0.3 --out runs/nn-20 > runs/nn-20.log 2>&1
echo NN20_DONE
