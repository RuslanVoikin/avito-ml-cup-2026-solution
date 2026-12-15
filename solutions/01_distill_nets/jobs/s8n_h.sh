# Session 8 night, GPU 0 after nn-88 (replaces the nn-90 match-aux 0.3 test: the goal is the best blend by the
# morning): nn-91 = nn-88's recipe (4+3, COUPLED fp16 SSL = the most complementary family, w 2) with seed 19, 9 epochs
# (~3.5 h sharing GPU 0) -> one more strong, diverse member for blend-15. Default code path (no --fast).
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0
until grep -q "^NN88_DONE" runs/s8n_d-job.log 2>/dev/null; do sleep 60; done
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
.venv/bin/python -I scripts/train_nn.py $TRAIN --amp fp16 --ema 0.999 --distill runs/teacher2 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 9 --cross-layers 4 --hist-layers 3 --fp32-head --hist-mask 0.15 --mask-aux 1.0 --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --seed 19 --out runs/nn-91 > runs/nn-91.log 2>&1
echo NN91_DONE
