# Session 7, box 1 after nn-54 (next to nn-55): nn-56 = the two 4-epoch winners together with distillation —
# nn-09 config + bigger item tower (--item-hidden 4 --item-layers 3, nn-49 +0.0014) + cross-head 2 (nn-50 +0.0008)
# + distillation from the 4-model teacher (softmax, weight 1; nn-51 +0.0048 with nn-38 alone as the teacher), fp16.
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "^NN54_DONE" runs/s7_tail2-job.log 2>/dev/null; do sleep 60; done
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
.venv/bin/python -I scripts/train_nn.py $TRAIN --epochs 4 --eval-every 8000 --hist-layers 1 --seed 2 --ema 0.999 --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --amp fp16 --distill runs/teacher4 --distill-form softmax --distill-weight 1.0 --out runs/nn-56 > runs/nn-56.log 2>&1
echo NN56_DONE
