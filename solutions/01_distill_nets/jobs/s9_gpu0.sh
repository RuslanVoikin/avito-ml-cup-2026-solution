# Session 9 (2×4090, Norway) decision gates, GPU 0. After teacher-2 is rebuilt (jobs/s8_teacher.sh):
#   slot 1: nn-ta = half-data teacher A (nn-60 recipe on chunks 0-3, KD w 2 from teacher-2) -> scores chunks 4-7 (OOF)
#   slot 2: nn-95 = G1, nn-60 recipe with --distill-form neg (KD over the negatives only), seed 2 (vs nn-60 0.38893)
#   then:   nn-97 = G2 student of teacher-oof (cross-fitted), seed 2; after nn-95: nn-99 = G3 nn-60 recipe --fast seed 3
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0
until grep -q "^TEACHER2_DONE" runs/s8_teacher-job.log 2>/dev/null; do sleep 30; done
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
A="--train data/compact/train_000_063 --train data/compact/train_064_127 --train data/compact/train_128_191 --train data/compact/train_192_255"
B_SCORE="--score-split data/compact/train_256_319 --score-split data/compact/train_320_383 --score-split data/compact/train_384_447 --score-split data/compact/train_448_511"
R="--amp fp16 --ema 0.999 --eval-every 8000 --epochs 4 --hist-layers 1 --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --distill-weight 2.0"
(
  .venv/bin/python -I scripts/train_nn.py $A $R --distill runs/teacher2 --distill-form softmax --seed 21 --out runs/nn-ta > runs/nn-ta.log 2>&1
  echo NNTA_DONE
  .venv/bin/python -I scripts/rescore_nn.py --run runs/nn-ta --skip-test $B_SCORE --out runs/nn-ta-oof > runs/nn-ta-oof.log 2>&1
  echo TAOOF_DONE
  until grep -q "^TEACHER_OOF_DONE" runs/s9_oof-job.log 2>/dev/null; do sleep 30; done
  .venv/bin/python -I scripts/train_nn.py $ALL $R --distill runs/teacher-oof --distill-form softmax --seed 2 --out runs/nn-97 > runs/nn-97.log 2>&1
  echo NN97_DONE
) &
(
  .venv/bin/python -I scripts/train_nn.py $ALL $R --distill runs/teacher2 --distill-form neg --seed 2 --out runs/nn-95 > runs/nn-95.log 2>&1
  echo NN95_DONE
  .venv/bin/python -I scripts/train_nn.py $ALL $R --distill runs/teacher2 --distill-form softmax --seed 3 --fast --out runs/nn-99 > runs/nn-99.log 2>&1
  echo NN99_DONE
) &
wait
echo GPU0_DONE
