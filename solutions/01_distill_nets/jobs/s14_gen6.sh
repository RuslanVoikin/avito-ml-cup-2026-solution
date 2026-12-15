# Session 14 (2026-11-06 11:20 MSK), generation 6: teacher-6 = z-avg of the 7 blend-21-g5t5 members
# (NN + GBDT group 0.39409 = best on val): gen 5 nn-134 / 135 / 137 + gen 4/4b nn-130 / 132 / 120 / 121.
# Students (KD w 2, 16 ep, --fast) with the SSL family doubled (nn-137 SSL = best single 0.39325):
#   GPU 0: nn-138 4+3 + SSL (seed 81), nn-139 3+2 (seed 82); GPU 1: nn-140 4+3 + SSL (seed 83), nn-141 4+3 (seed 84).
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "^BOOT_EXIT=0" runs/build_all.log 2>/dev/null; do sleep 30; done
until [ -f runs/UPLOAD_DONE ]; do sleep 30; done
SPLITS=$(for d in data/compact/train_*_*; do printf -- "--score-split %s " "$d"; done)
MEMBERS="nn-134 nn-135 nn-137 nn-130 nn-132 nn-120 nn-121"
lane() { gpu=$1; shift; for r in "$@"; do CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -I scripts/rescore_nn.py --run runs/$r --skip-test $SPLITS --out runs/$r-tr > runs/$r-tr.log 2>&1; echo "RESCORED $r $(grep -o '"val": [0-9.]*' runs/$r-tr/run.json | head -1)"; done; }
lane 0 nn-137 nn-130 &
lane 0 nn-134 nn-120 &
lane 1 nn-135 nn-132 &
lane 1 nn-121 &
wait
CHUNKS=$(for d in data/compact/train_*_*; do printf -- "--split %s " "$d"; done)
RUNS=$(for r in $MEMBERS; do printf -- "--run runs/%s-tr " "$r"; done)
.venv/bin/python -I scripts/make_teacher.py $CHUNKS $RUNS --out runs/teacher6 > runs/teacher6.log 2>&1
echo TEACHER6_DONE
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
K="--amp fp16 --ema 0.999 --distill runs/teacher6 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 16 --fast"
SSL="--cross-layers 4 --hist-layers 3 --fp32-head --hist-mask 0.15 --mask-aux 1.0 --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2"
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $K $SSL --seed 81 --out runs/nn-138 > runs/nn-138.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $K --cross-layers 3 --hist-layers 2 --fp32-head --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --seed 82 --out runs/nn-139 > runs/nn-139.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/train_nn.py $ALL $K $SSL --seed 83 --out runs/nn-140 > runs/nn-140.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/train_nn.py $ALL $K --cross-layers 4 --hist-layers 3 --fp32-head --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --seed 84 --out runs/nn-141 > runs/nn-141.log 2>&1 &
wait
echo GEN6_DONE
