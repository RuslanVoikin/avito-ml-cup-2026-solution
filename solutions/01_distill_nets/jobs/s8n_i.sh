# Session 8 night, GPU 0 after nn-89 (the match-aux 0.1 test): nn-92 = nn-63's recipe (3+2, fp32 head, COUPLED fp16
# SSL, item tower 4x / 3, cross-head 2) at w 2 with seed 20, 8 epochs (~3 h sharing GPU 0) -> another coupled-SSL member
# of a different depth for blend-15. Default code path (no --fast).
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0
until grep -q "^NN89_DONE" runs/s8n_e-job.log 2>/dev/null; do sleep 60; done
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
.venv/bin/python -I scripts/train_nn.py $TRAIN --amp fp16 --ema 0.999 --distill runs/teacher2 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 8 --cross-layers 3 --hist-layers 2 --fp32-head --hist-mask 0.15 --mask-aux 1.0 --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --seed 20 --out runs/nn-92 > runs/nn-92.log 2>&1
echo NN92_DONE
