# Session 8 extra 4-epoch tests for the slots that free up while nn-57 still trains (nn-59 config: 2 + 1, item tower
# 4× / 3, cross-head 2, seed 2, teacher-2): nn-66 width d 192 on GPU 0 after nn-64 (width lost −0.001 without
# distillation; KD makes bigger models pay: KDEF arXiv 2411.16122 and our item-tower results), nn-67 cross-head 4 on
# GPU 1 after nn-62 (cross-head 2 gave +0.0015).
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
D="--amp fp16 --ema 0.999 --distill runs/teacher2 --distill-form softmax --distill-weight 1.0 --eval-every 8000"
S="--epochs 4 --hist-layers 1 --item-mlp --item-hidden 4 --item-layers 3 --seed 2"
(
    until grep -q "^NN64_DONE" runs/s8_g0-job.log 2>/dev/null; do sleep 60; done
    CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $TRAIN $D $S --cross-head 2 --d 192 --out runs/nn-66 > runs/nn-66.log 2>&1
    echo NN66_DONE
) &
(
    until grep -q "^NN62_DONE" runs/s8_g1-job.log 2>/dev/null; do sleep 60; done
    CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/train_nn.py $TRAIN $D $S --cross-head 4 --out runs/nn-67 > runs/nn-67.log 2>&1
    echo NN67_DONE
) &
wait
echo EXTRA_DONE
