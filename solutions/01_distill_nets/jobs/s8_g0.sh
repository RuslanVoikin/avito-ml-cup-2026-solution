# Session 8, GPU 0 after teacher-2 (born-again round 2, students distilled from teacher-2, softmax KL, weight 1, fp16):
# nn-57 = full recipe at depth 4 + 3 (nn-31: +0.0012 over 3 + 2) + fp32 head + fp16 SSL + item tower 4× / 3 layers
# + cross-head 2, 12 epochs, seed 7 (the main model); next to it nn-58 = the nn-56 config (2 + 1, item tower 4× / 3,
# cross-head 2) for 12 epochs instead of 4, seed 8; then nn-64 = nn-59 + fp16 SSL (does SSL add under distillation?).
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0
until grep -q "^TEACHER2_DONE" runs/s8_teacher-job.log 2>/dev/null; do sleep 30; done
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
D="--amp fp16 --ema 0.999 --distill runs/teacher2 --distill-form softmax --distill-weight 1.0 --eval-every 8000"
.venv/bin/python -I scripts/train_nn.py $TRAIN $D --epochs 12 --cross-layers 4 --hist-layers 3 --fp32-head --hist-mask 0.15 --mask-aux 1.0 --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --seed 7 --out runs/nn-57 > runs/nn-57.log 2>&1 &
.venv/bin/python -I scripts/train_nn.py $TRAIN $D --epochs 12 --hist-layers 1 --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --seed 8 --out runs/nn-58 > runs/nn-58.log 2>&1
echo NN58_DONE
.venv/bin/python -I scripts/train_nn.py $TRAIN $D --epochs 4 --hist-layers 1 --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --hist-mask 0.15 --mask-aux 1.0 --seed 2 --out runs/nn-64 > runs/nn-64.log 2>&1
echo NN64_DONE
wait
echo NN57_DONE
