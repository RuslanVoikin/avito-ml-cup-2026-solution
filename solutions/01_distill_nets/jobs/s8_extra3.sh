# Session 8: nn-69 = nn-59 (2 + 1, item tower 4× / 3, cross-head 2, teacher-2, seed 2, 4 ep) + importance weights of
# the train feeds towards val's (candidate count, history length) cells (--reweight-to; val / test feeds are longer
# with shorter histories: M mean 96–102 vs 78, H = 256 29% vs 42%; weights 0.49–1.84, ESS 0.87). On GPU 1 after nn-68
# (as a third job next to two trainings it ran out of memory at once).
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=1
until grep -q "^NN68_DONE" runs/s8_extra2-job.log 2>/dev/null; do sleep 60; done
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
.venv/bin/python -I scripts/train_nn.py $TRAIN --amp fp16 --ema 0.999 --distill runs/teacher2 --distill-form softmax --distill-weight 1.0 --eval-every 8000 --epochs 4 --hist-layers 1 --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --seed 2 --reweight-to data/compact/val --out runs/nn-69 > runs/nn-69.log 2>&1
echo NN69_DONE
