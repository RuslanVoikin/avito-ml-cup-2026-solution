# Session 8, GPU 1 after teacher-2: 4-epoch tests on the nn-56 config (2 + 1, item tower 4× / 3, cross-head 2, seed 2,
# distilled from teacher-2; paired with nn-56 = the same run distilled from teacher4: 0.38792):
# nn-59 teacher-2 as is, nn-60 distill weight 2, nn-61 item tower 8× / 4 layers, nn-62 + item category embedding.
# Next to them after the PL fine-tunes: nn-63 = nn-55's recipe (3 + 2, fp32 head, fp16 SSL) + item tower 4× / 3
# + cross-head 2 + teacher-2, 8 epochs, seed 9 (vs nn-55 0.38787), then nn-65 = nn-59 with distill temperature 2.
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=1
until grep -q "^TEACHER2_DONE" runs/s8_teacher-job.log 2>/dev/null; do sleep 30; done
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
D="--amp fp16 --ema 0.999 --distill runs/teacher2 --distill-form softmax --eval-every 8000"
S="--epochs 4 --hist-layers 1 --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --seed 2"
(
    .venv/bin/python -I scripts/train_nn.py $TRAIN $D $S --distill-weight 1.0 --out runs/nn-59 > runs/nn-59.log 2>&1
    echo NN59_DONE
    .venv/bin/python -I scripts/train_nn.py $TRAIN $D $S --distill-weight 2.0 --out runs/nn-60 > runs/nn-60.log 2>&1
    echo NN60_DONE
    .venv/bin/python -I scripts/train_nn.py $TRAIN $D --epochs 4 --hist-layers 1 --item-mlp --item-hidden 8 --item-layers 4 --cross-head 2 --seed 2 --distill-weight 1.0 --out runs/nn-61 > runs/nn-61.log 2>&1
    echo NN61_DONE
    .venv/bin/python -I scripts/train_nn.py $TRAIN $D $S --item-mlp-cat --distill-weight 1.0 --out runs/nn-62 > runs/nn-62.log 2>&1
    echo NN62_DONE
) &
until grep -q "^PL_DONE" runs/s8_pl-job.log 2>/dev/null; do sleep 30; done
.venv/bin/python -I scripts/train_nn.py $TRAIN $D --distill-weight 1.0 --epochs 8 --cross-layers 3 --hist-layers 2 --fp32-head --hist-mask 0.15 --mask-aux 1.0 --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --seed 9 --out runs/nn-63 > runs/nn-63.log 2>&1
echo NN63_DONE
.venv/bin/python -I scripts/train_nn.py $TRAIN $D $S --distill-weight 1.0 --distill-temp 2.0 --out runs/nn-65 > runs/nn-65.log 2>&1
echo NN65_DONE
wait
echo G1_DONE
