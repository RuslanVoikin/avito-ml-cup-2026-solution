# Session 12 (generation 4), GPU 1 after teacher-4s: long students at KD weight 4:
#   nn-120 = nn-105's recipe (small d 192; gen-3 0.39132), seed 43
#   nn-121 = nn-76's recipe (4+3 + decoupled fp16 SSL; gen-2 0.39127 = best gen-2 single) for diversity; under --fast the
#            SSL mask head is sync-free (verified equal to the default head, 2026-11-05), seed 44
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=1
until grep -q "^TEACHER4S_DONE" runs/s12_teacher-job.log 2>/dev/null; do sleep 30; done
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
K="--amp fp16 --ema 0.999 --distill runs/teacher4s --distill-form softmax --distill-weight 4.0 --eval-every 8000 --epochs 16 --fast"
.venv/bin/python -I scripts/train_nn.py $ALL $K --hist-layers 1 --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --d 192 --seed 43 --out runs/nn-120 > runs/nn-120.log 2>&1 &
.venv/bin/python -I scripts/train_nn.py $ALL $K --cross-layers 4 --hist-layers 3 --fp32-head --hist-mask 0.15 --mask-aux 1.0 --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --seed 44 --out runs/nn-121 > runs/nn-121.log 2>&1 &
wait
echo GPU1_DONE
