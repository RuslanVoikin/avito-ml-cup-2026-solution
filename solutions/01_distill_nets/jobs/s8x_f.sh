# Session 8 extension: consistent-augmentation distillation (Beyer et al. CVPR 2022): online teachers nn-55 + nn-56
# (= teacher-2's members, scored on every training batch in eval mode) and the batch augmented for both teacher and
# student: drop 20% of each feed's candidates and 20% of the history events. nn-79 = the nn-60
# recipe (2 + 1, item tower 4× / 3, cross-head 2, w 2, seed 2, 4 ep), paired with nn-60. GPU 0 after NN77_DONE.
# (replaces the --pop-c1 tests: c1 popularity is ~4× denser in train than in val / test, and density-matched c3 gave 0)
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0
until grep -q "^NN77_DONE" runs/s8x_d-job.log 2>/dev/null; do sleep 60; done
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
.venv/bin/python -I scripts/train_nn.py $TRAIN --amp fp16 --ema 0.999 --online-teacher runs/nn-55 --online-teacher runs/nn-56 --aug-cand-drop 0.2 --aug-hist-drop 0.2 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 4 --hist-layers 1 --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --seed 2 --out runs/nn-79 > runs/nn-79.log 2>&1
echo NN-79_DONE | tr -d -
