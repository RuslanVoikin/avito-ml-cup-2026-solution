# Session 8 night, GPU 1 after nn-85: throughput benchmark of train_nn.py --fast (fewer device -> host syncs per step)
# on the nn-60 recipe and the 4+3 d192 decoupled-SSL recipe, 6 min each, default then --fast, next to nn-86 (same background load) -> compare the steps
# at the timeout eval. GPU 1 then stays with nn-86 alone (it must end before the morning backup).
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=1
until grep -q "^NN85_DONE" runs/s8n_a-job.log 2>/dev/null; do sleep 60; done
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
R="--amp fp16 --ema 0.999 --distill runs/teacher2 --distill-form softmax --eval-every 100000 --epochs 4 --hist-layers 1 --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --seed 2 --distill-weight 2.0 --max-minutes 6"
.venv/bin/python -I scripts/train_nn.py $TRAIN $R --out runs/bench-default > runs/bench-default.log 2>&1
.venv/bin/python -I scripts/train_nn.py $TRAIN $R --fast --out runs/bench-fast > runs/bench-fast.log 2>&1
R2="--amp fp16 --ema 0.999 --distill runs/teacher2 --distill-form softmax --eval-every 100000 --epochs 14 --cross-layers 4 --hist-layers 3 --fp32-head --hist-mask 0.15 --mask-aux 1.0 --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --d 192 --seed 15 --distill-weight 2.0 --max-minutes 6"
.venv/bin/python -I scripts/train_nn.py $TRAIN $R2 --out runs/bench-ssl-default > runs/bench-ssl-default.log 2>&1
.venv/bin/python -I scripts/train_nn.py $TRAIN $R2 --fast --out runs/bench-ssl-fast > runs/bench-ssl-fast.log 2>&1
echo BENCH_DONE
