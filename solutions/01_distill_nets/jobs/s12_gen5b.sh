# Session 12, generation 5 (parametrised, launched by hand once the teacher set and KD weight are chosen):
#   MEMBERS="nn-118 nn-120 nn-121" W=2 bash jobs/s12_gen5b.sh
# Started 17:25 MSK while nn-131 still trains on GPU 0: rescores the members not yet rescored on GPU 1 (one at a time),
# teacher-5 = z-avg → runs/teacher5, then 4 long students (16 ep, --fast, KD weight W): GPU 1 at once nn-136 (small
# d 192, seed 73) + nn-137 (4+3 + SSL, seed 74); GPU 0 after nn-131: nn-134 (3+2, seed 71) + nn-135 (4+3, seed 72).
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
: "${MEMBERS:?}" "${W:?}"
done_run() { [ -f runs/$1/run.json ] && grep -q '"best_val"' runs/$1/run.json; }
SPLITS=$(for d in data/compact/train_*_*; do printf -- "--score-split %s " "$d"; done)
for r in $MEMBERS; do
  [ -f runs/$r-tr/run.json ] && continue
  CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/rescore_nn.py --run runs/$r --skip-test $SPLITS --out runs/$r-tr > runs/$r-tr.log 2>&1
done
for r in $MEMBERS; do echo "RESCORED $r $(grep -o '"val": [0-9.]*' runs/$r-tr/run.json | head -1)"; done
CHUNKS=$(for d in data/compact/train_*_*; do printf -- "--split %s " "$d"; done)
RUNS=$(for r in $MEMBERS; do printf -- "--run runs/%s-tr " "$r"; done)
.venv/bin/python -I scripts/make_teacher.py $CHUNKS $RUNS --out runs/teacher5 > runs/teacher5.log 2>&1
echo TEACHER5_DONE
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
K="--amp fp16 --ema 0.999 --distill runs/teacher5 --distill-form softmax --distill-weight $W --eval-every 8000 --epochs 16 --fast"
( until done_run nn-131; do sleep 60; done
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $K --cross-layers 3 --hist-layers 2 --fp32-head --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --seed 71 --out runs/nn-134 > runs/nn-134.log 2>&1 &
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $K --cross-layers 4 --hist-layers 3 --fp32-head --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --seed 72 --out runs/nn-135 > runs/nn-135.log 2>&1 &
  wait ) &
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/train_nn.py $ALL $K --hist-layers 1 --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --d 192 --seed 73 --out runs/nn-136 > runs/nn-136.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/train_nn.py $ALL $K --cross-layers 4 --hist-layers 3 --fp32-head --hist-mask 0.15 --mask-aux 1.0 --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --seed 74 --out runs/nn-137 > runs/nn-137.log 2>&1 &
wait
echo GEN5_DONE
