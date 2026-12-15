# Session 4, GPU queue B (runs next to queue A): training length, loss, width — one change each vs nn-09.
# Seeds of one config are ~0.98 correlated and add only +0.0003–0.0006 in fp32 blends: no seed runs.
set -x
mkdir -p runs
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
NN=".venv/bin/python -I scripts/train_nn.py $TRAIN --eval-every 8000 --hist-layers 1 --seed 2 --ema 0.999"
$NN --epochs 8 --out runs/nn-19 > runs/nn-19.log 2>&1
echo NN19_DONE
$NN --epochs 4 --ndcg-weight 1.0 --out runs/nn-15 > runs/nn-15.log 2>&1
echo NN15_DONE
$NN --epochs 4 --no-pos --out runs/nn-17 > runs/nn-17.log 2>&1
echo NN17_DONE
# Wide last: by then queue A is mostly done, so the larger model has the GPU memory to itself.
# Wide (nn-05 fell 0.364 → 0.351 in bf16 eval with lr 1e-3; retried with fp32 eval/head and lower lr).
$NN --epochs 4 --d 256 --cross-layers 3 --lr 5e-4 --fp32-head --patience 3 --out runs/nn-22 > runs/nn-22.log 2>&1
echo NN22_DONE
