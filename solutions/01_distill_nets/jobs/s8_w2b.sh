# Session 8 tail, GPU 1 slot A after nn-61 (nn-62 skipped): distillation weight 2, paired with nn-60:
# nn-67 cross-head 4, then the privileged-future test (see jobs/s8_pf.sh, now at weight 2): nn-70 teacher with the
# future events as extra keys and no distillation on feeds with future, its train logits with the future override
# teacher-2 there (runs/teacher-pf), nn-71 = the nn-60 student distilled from teacher-pf.
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
S="--amp fp16 --ema 0.999 --distill-form softmax --eval-every 8000 --epochs 4 --hist-layers 1 --item-mlp --item-hidden 4 --item-layers 3 --seed 2"

export CUDA_VISIBLE_DEVICES=1
until grep -q "^NN62_DONE" runs/s8_g1-job.log 2>/dev/null; do sleep 60; done
SPLITS=$(for d in data/compact/train_*_*; do printf -- "--score-split %s " "$d"; done)
CHUNKS=$(for d in data/compact/train_*_*; do printf -- "--split %s " "$d"; done)
.venv/bin/python -I scripts/train_nn.py $TRAIN $S --distill runs/teacher2 --distill-weight 2.0 --cross-head 4 --out runs/nn-67 > runs/nn-67.log 2>&1
echo NN67_DONE
.venv/bin/python -I scripts/train_nn.py $TRAIN $S --distill runs/teacher2 --distill-weight 2.0 --cross-head 2 --future-dir data/future --distill-skip-future --out runs/nn-70 > runs/nn-70.log 2>&1
echo NN70_DONE
.venv/bin/python -I scripts/rescore_nn.py --run runs/nn-70 --skip-test $SPLITS --future-dir data/future --out runs/nn-70-oof > runs/nn-70-oof.log 2>&1
.venv/bin/python -I scripts/mix_teacher.py $CHUNKS --base runs/teacher2 --override runs/nn-70-oof --future-dir data/future --out runs/teacher-pf > runs/teacher-pf.log 2>&1
echo TEACHERPF_DONE
.venv/bin/python -I scripts/train_nn.py $TRAIN $S --distill runs/teacher-pf --distill-weight 2.0 --cross-head 2 --out runs/nn-71 > runs/nn-71.log 2>&1
echo NN71_DONE
