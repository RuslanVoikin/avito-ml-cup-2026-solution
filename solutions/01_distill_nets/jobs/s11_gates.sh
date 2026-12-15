# Session 11 gates on GPU 1 once nn-106 / nn-107 are done (4 ep, nn-60 recipe, --fast, 2 seeds each; vs the teacher-3
# students nn-100…103 at w 2: mean 0.38952):
#   nn-108 / nn-109 = teacher-3 at distill weight 4 (w 2 was tuned on the weaker teacher-2), seeds 2 / 3
#   nn-110 / nn-111 = teacher-3g (label-gated members, CA-MKD, temp 0.5) at w 2, seeds 2 / 3
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=1
until grep -q "^GPU1_DONE" runs/s11_gpu1-job.log 2>/dev/null && grep -q "^T3G_DONE" runs/teacher3g.log 2>/dev/null; do sleep 60; done
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
R="--amp fp16 --ema 0.999 --eval-every 8000 --epochs 4 --hist-layers 1 --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --distill-form softmax --fast"
.venv/bin/python -I scripts/train_nn.py $ALL $R --distill runs/teacher3 --distill-weight 4.0 --seed 2 --out runs/nn-108 > runs/nn-108.log 2>&1 &
.venv/bin/python -I scripts/train_nn.py $ALL $R --distill runs/teacher3g --distill-weight 2.0 --seed 2 --out runs/nn-110 > runs/nn-110.log 2>&1 &
wait
echo GATES_A_DONE
.venv/bin/python -I scripts/train_nn.py $ALL $R --distill runs/teacher3 --distill-weight 4.0 --seed 3 --out runs/nn-109 > runs/nn-109.log 2>&1 &
.venv/bin/python -I scripts/train_nn.py $ALL $R --distill runs/teacher3g --distill-weight 2.0 --seed 3 --out runs/nn-111 > runs/nn-111.log 2>&1 &
wait
echo GATES_DONE
