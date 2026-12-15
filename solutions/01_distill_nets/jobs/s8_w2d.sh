# Session 8 tail, GPU 0 slot A after nn-57: nn-72 = nn-60 with distillation weight 4 (2 beat 1 by +0.0014).
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
S="--amp fp16 --ema 0.999 --distill-form softmax --eval-every 8000 --epochs 4 --hist-layers 1 --item-mlp --item-hidden 4 --item-layers 3 --seed 2"

export CUDA_VISIBLE_DEVICES=0
until grep -q "^NN57_DONE" runs/s8_g0-job.log 2>/dev/null; do sleep 60; done
.venv/bin/python -I scripts/train_nn.py $TRAIN $S --distill runs/teacher2 --distill-weight 4.0 --cross-head 2 --out runs/nn-72 > runs/nn-72.log 2>&1
echo NN72_DONE
