# Session 7, box 1 after the 4-epoch distillation students (replaces s7_tail.sh): nn-54 = item MLP alone (4090 fp16
# same-platform reference, 4 ep) and nn-55 = the full recipe (depth 3 cross + 2 history, fp32 head, fp16 SSL, item MLP)
# distilled from the 4-model ensemble teacher (SDR affine form, weight 1), 8 epochs, seed 6.
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "^NN52_DONE" runs/s7_distill-job.log 2>/dev/null; do sleep 60; done
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
.venv/bin/python -I scripts/train_nn.py $TRAIN --epochs 4 --eval-every 8000 --hist-layers 1 --seed 2 --ema 0.999 --item-mlp --amp fp16 --out runs/nn-54 > runs/nn-54.log 2>&1 &
until grep -q "^TEACHER4_DONE" runs/s7_teacher4-job.log 2>/dev/null; do sleep 60; done
.venv/bin/python -I scripts/train_nn.py $TRAIN --epochs 8 --eval-every 8000 --cross-layers 3 --hist-layers 2 --fp32-head --hist-mask 0.15 --mask-aux 1.0 --item-mlp --amp fp16 --seed 6 --ema 0.999 --distill runs/teacher4 --distill-form affine --distill-weight 1.0 --out runs/nn-55 > runs/nn-55.log 2>&1 &
wait
echo NN54_DONE
echo NN55_DONE
