# Session 19, phase 3b = generation-13 students, started by jobs/s19_prep13.sh only after runs/GO13.
# Config (vectors / PEP gates / teacher members) from runs/gen13.env written by the prep step; teacher = runs/teacher13.
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source runs/gen13.env
PEPFLAG=""; [ "$PEP" = 1 ] && PEPFLAG="--pep-gates"
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
K="--amp fp16 --ema 0.999 --distill runs/teacher13 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 12 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states"
ARCH="--cross-layers 4 --hist-layers 3 --d 192 --fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --hist-mask 0.15 --mask-aux 1.0"
( CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/train_nn.py $ALL $K $ARCH --i2v-dir $VEC $PEPFLAG --seed 601 --out runs/nn-173 > runs/nn-173.log 2>&1 &
  sleep 180
  CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/train_nn.py $ALL $K $ARCH --i2v-dir $VEC $PEPFLAG --seed 602 --out runs/nn-174 > runs/nn-174.log 2>&1 &
  wait ) &
( CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $K $ARCH --i2v-dir $VEC $PEPFLAG --drop-path 0.1 --seed 601 --out runs/nn-175 > runs/nn-175.log 2>&1 &
  sleep 180
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $K $ARCH --i2v-dir $VEC $PEPFLAG --kd-extra data/compact/test --kd-extra-times 4 --seed 601 --out runs/nn-176 > runs/nn-176.log 2>&1 &
  wait ) &
wait
echo GEN13_DONE >> runs/s19_markers.log
