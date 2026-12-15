# Session 8 extension, GPU 0 slot A after nn-72: nn-76 = nn-75 + decoupled fp16 SSL (--hist-mask 0.15 --mask-aux 1.0
# --mask-separate: the masked history only feeds the SSL head, ranking / distillation read the full history), seed 10.
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0
until grep -q "^NN72_DONE" runs/s8_w2d-job.log 2>/dev/null; do sleep 60; done
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
.venv/bin/python -I scripts/train_nn.py $TRAIN --amp fp16 --ema 0.999 --distill runs/teacher2 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 12 --cross-layers 4 --hist-layers 3 --fp32-head --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --hist-mask 0.15 --mask-aux 1.0 --mask-separate --seed 10 --out runs/nn-76 > runs/nn-76.log 2>&1
echo NN76_DONE
