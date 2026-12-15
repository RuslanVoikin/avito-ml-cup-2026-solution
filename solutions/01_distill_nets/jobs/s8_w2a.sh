# Session 8 tail, GPU 0 slot B after nn-58 (the weight-1 nn-64 is skipped by a pre-created dir): 4-epoch tests with
# distillation weight 2 (nn-60: 0.38893 vs 0.38752 at weight 1), paired with nn-60 (teacher-2, seed 2):
# nn-64 + fp16 SSL, nn-66 width d 192, nn-73 PLD (Plackett-Luce distillation, --distill-form pl).
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
S="--amp fp16 --ema 0.999 --distill-form softmax --eval-every 8000 --epochs 4 --hist-layers 1 --item-mlp --item-hidden 4 --item-layers 3 --seed 2"

export CUDA_VISIBLE_DEVICES=0
until grep -q "^NN64_DONE" runs/s8_g0-job.log 2>/dev/null; do sleep 60; done
.venv/bin/python -I scripts/train_nn.py $TRAIN $S --distill runs/teacher2 --distill-weight 2.0 --cross-head 2 --hist-mask 0.15 --mask-aux 1.0 --out runs/nn-64w > runs/nn-64w.log 2>&1
echo NN64W_DONE
.venv/bin/python -I scripts/train_nn.py $TRAIN $S --distill runs/teacher2 --distill-weight 2.0 --cross-head 2 --d 192 --out runs/nn-66 > runs/nn-66.log 2>&1
echo NN66_DONE
.venv/bin/python -I scripts/train_nn.py $TRAIN $S --distill runs/teacher2 --distill-weight 2.0 --cross-head 2 --distill-form pl --out runs/nn-73 > runs/nn-73.log 2>&1
echo NN73_DONE
