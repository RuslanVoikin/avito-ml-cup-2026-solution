# Session 9 decision gates, GPU 1. After teacher-2:
#   slot 1: nn-tb = half-data teacher B (nn-60 recipe on chunks 4-7, KD w 2 from teacher-2) -> scores chunks 0-3 (OOF)
#   slot 2: nn-96 = G3 control, nn-60 recipe default path seed 3 (pairs with nn-99 = same with --fast)
#   then:   nn-98 = G2 student of teacher-mix = z-avg(teacher-2, teacher-oof), seed 2
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=1
until grep -q "^TEACHER2_DONE" runs/s8_teacher-job.log 2>/dev/null; do sleep 30; done
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
B="--train data/compact/train_256_319 --train data/compact/train_320_383 --train data/compact/train_384_447 --train data/compact/train_448_511"
A_SCORE="--score-split data/compact/train_000_063 --score-split data/compact/train_064_127 --score-split data/compact/train_128_191 --score-split data/compact/train_192_255"
R="--amp fp16 --ema 0.999 --eval-every 8000 --epochs 4 --hist-layers 1 --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --distill-weight 2.0"
(
  .venv/bin/python -I scripts/train_nn.py $B $R --distill runs/teacher2 --distill-form softmax --seed 22 --out runs/nn-tb > runs/nn-tb.log 2>&1
  echo NNTB_DONE
  .venv/bin/python -I scripts/rescore_nn.py --run runs/nn-tb --skip-test $A_SCORE --out runs/nn-tb-oof > runs/nn-tb-oof.log 2>&1
  echo TBOOF_DONE
  until grep -q "^TEACHER_OOF_DONE" runs/s9_oof-job.log 2>/dev/null; do sleep 30; done
  .venv/bin/python -I scripts/train_nn.py $ALL $R --distill runs/teacher-mix --distill-form softmax --seed 2 --out runs/nn-98 > runs/nn-98.log 2>&1
  echo NN98_DONE
) &
(
  .venv/bin/python -I scripts/train_nn.py $ALL $R --distill runs/teacher2 --distill-form softmax --seed 3 --out runs/nn-96 > runs/nn-96.log 2>&1
  echo NN96_DONE
) &
wait
echo GPU1_DONE
