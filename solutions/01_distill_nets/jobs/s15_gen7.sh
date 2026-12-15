# Session 15 (2026-11-06 23:35 MSK, overnight): generation 7 = the END-OF-FEED BIAS generation (gate +0.0016 at 4 ep).
# teacher-7 = z-avg of blend-23-g56a's members (val 0.39625 = best): nn-134 / 135 / 137 (gen 5) + nn-141 / 138 (gen 6).
# Students: --end-bias, KD w 2, 16 ep, --fast: GPU 0 nn-146 (4+3 SSL, seed 91) + nn-147 (3+2, seed 92);
#           GPU 1 nn-148 (4+3 SSL, seed 93) + nn-149 (4+3, seed 94).
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "^BOOT_EXIT=0" runs/build_all.log 2>/dev/null; do sleep 30; done
until [ -f runs/UPLOAD_DONE ]; do sleep 30; done
SPLITS=$(for d in data/compact/train_*_*; do printf -- "--score-split %s " "$d"; done)
lane() { gpu=$1; shift; for r in "$@"; do CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -I scripts/rescore_nn.py --run runs/$r --skip-test $SPLITS --out runs/$r-tr > runs/$r-tr.log 2>&1; echo "RESCORED $r $(grep -o '"val": [0-9.]*' runs/$r-tr/run.json | head -1)"; done; }
lane 0 nn-137 nn-141 &
lane 0 nn-134 &
lane 1 nn-135 &
lane 1 nn-138 &
wait
CHUNKS=$(for d in data/compact/train_*_*; do printf -- "--split %s " "$d"; done)
RUNS=$(for r in nn-134 nn-135 nn-137 nn-141 nn-138; do printf -- "--run runs/%s-tr " "$r"; done)
.venv/bin/python -I scripts/make_teacher.py $CHUNKS $RUNS --out runs/teacher7 > runs/teacher7.log 2>&1
echo TEACHER7_DONE
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
K="--amp fp16 --ema 0.999 --distill runs/teacher7 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 16 --fast --end-bias"
SSL="--cross-layers 4 --hist-layers 3 --fp32-head --hist-mask 0.15 --mask-aux 1.0 --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2"
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $K $SSL --seed 91 --out runs/nn-146 > runs/nn-146.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $K --cross-layers 3 --hist-layers 2 --fp32-head --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --seed 92 --out runs/nn-147 > runs/nn-147.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/train_nn.py $ALL $K $SSL --seed 93 --out runs/nn-148 > runs/nn-148.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/train_nn.py $ALL $K --cross-layers 4 --hist-layers 3 --fp32-head --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --seed 94 --out runs/nn-149 > runs/nn-149.log 2>&1 &
wait
echo GEN7_DONE
