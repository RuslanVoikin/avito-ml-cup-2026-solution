# Session 8 night, GPU 0 after NN-92 (idle window while nn-86 finishes on GPU 1): nn-94 = capacity probe: nn-60 recipe at d 256 (nn-66 d 192 0.38962, nn-60 d 128 0.38893), 4 ep, --fast.
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0
until grep -q "^NN92_DONE" runs/s8n_i-job.log 2>/dev/null; do sleep 60; done
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
.venv/bin/python -I scripts/train_nn.py $TRAIN --amp fp16 --ema 0.999 --distill runs/teacher2 --distill-form softmax --eval-every 8000 --epochs 4 --hist-layers 1 --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --seed 2 --distill-weight 2.0 --d 256 --fast --out runs/nn-94 > runs/nn-94.log 2>&1
echo NN94_DONE
