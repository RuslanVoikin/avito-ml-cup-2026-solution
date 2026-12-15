# Session 8: first test of a privileged-future teacher (Privileged Features Distillation, Taobao KDD 2020).
# data/future (scripts/build_future.py): the user's events after each train feed, aligned with the next feed's
# history (16% of train feeds), without events on the feed's own candidates (those reveal the labels).
# nn-70 = teacher: nn-59 config + the future events as extra cross-attention keys, labels everywhere, distillation
# from teacher-2 only on feeds without future (--distill-skip-future); its train logits WITH the future override
# teacher-2 on the feeds that have one (scripts/mix_teacher.py -> runs/teacher-pf); nn-71 = the nn-59 student
# (seed 2) distilled from teacher-pf: paired with nn-59, it differs only in the teacher on 16% of the feeds.
# GPU 1 after nn-67 (nn-62 and nn-65 skipped by pre-created dirs to make room).
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=1
until grep -q "^NN67_DONE" runs/s8_extra-job.log 2>/dev/null; do sleep 60; done
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
SPLITS=$(for d in data/compact/train_*_*; do printf -- "--score-split %s " "$d"; done)
CHUNKS=$(for d in data/compact/train_*_*; do printf -- "--split %s " "$d"; done)
S="--amp fp16 --ema 0.999 --distill-form softmax --distill-weight 1.0 --eval-every 8000 --epochs 4 --hist-layers 1 --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --seed 2"
.venv/bin/python -I scripts/train_nn.py $TRAIN $S --distill runs/teacher2 --future-dir data/future --distill-skip-future --out runs/nn-70 > runs/nn-70.log 2>&1
echo NN70_DONE
.venv/bin/python -I scripts/rescore_nn.py --run runs/nn-70 --skip-test $SPLITS --future-dir data/future --out runs/nn-70-oof > runs/nn-70-oof.log 2>&1
.venv/bin/python -I scripts/mix_teacher.py $CHUNKS --base runs/teacher2 --override runs/nn-70-oof --future-dir data/future --out runs/teacher-pf > runs/teacher-pf.log 2>&1
echo TEACHERPF_DONE
.venv/bin/python -I scripts/train_nn.py $TRAIN $S --distill runs/teacher-pf --out runs/nn-71 > runs/nn-71.log 2>&1
echo NN71_DONE
