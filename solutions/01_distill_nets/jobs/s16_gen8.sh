# Session 16 (night, planned 2026-11-07): generation 8 = first generation whose TEACHER was itself trained with the
# end-of-feed correction: teacher-8 = z-avg of the gen-7 --end-bias students nn-146 / 147 / 148 / 149.
# Students (16 ep, --fast, KD w 2, --end-bias, --snap-evals 6, --post-contact-weight $PCW from the k09 gate), paired by seed
# to test TEACHER ANNEALING on long runs (BAM: KD weight falls linearly to 0.25 × w):
#   GPU 0: nn-150 4+3 SSL (seed 101, constant KD), nn-151 3+2 (seed 102, constant KD)
#   GPU 1: nn-152 4+3 SSL (seed 101, annealed KD), nn-153 3+2 (seed 102, annealed KD)
#   PCW=0.3 bash jobs/s16_gen8.sh   (or PCW=1.0 if the k09 gate fails)
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
: "${PCW:?}"
until grep -q "^BOOT_EXIT=0" runs/build_all.log 2>/dev/null; do sleep 30; done
until [ -f runs/UPLOAD_DONE ]; do sleep 30; done
SPLITS=$(for d in data/compact/train_*_*; do printf -- "--score-split %s " "$d"; done)
lane() { gpu=$1; shift; for r in "$@"; do CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -I scripts/rescore_nn.py --run runs/$r --skip-test $SPLITS --out runs/$r-tr > runs/$r-tr.log 2>&1; echo "RESCORED $r $(grep -o '"val": [0-9.]*' runs/$r-tr/run.json | head -1)"; done; }
lane 0 nn-146 & lane 0 nn-147 & lane 1 nn-148 & lane 1 nn-149 &
wait
CHUNKS=$(for d in data/compact/train_*_*; do printf -- "--split %s " "$d"; done)
RUNS=$(for r in nn-146 nn-147 nn-148 nn-149; do printf -- "--run runs/%s-tr " "$r"; done)
.venv/bin/python -I scripts/make_teacher.py $CHUNKS $RUNS --out runs/teacher8 > runs/teacher8.log 2>&1
echo TEACHER8_DONE
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
K="--amp fp16 --ema 0.999 --distill runs/teacher8 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 16 --fast --end-bias --snap-evals 6 --post-contact-weight $PCW"
SSL="--cross-layers 4 --hist-layers 3 --fp32-head --hist-mask 0.15 --mask-aux 1.0 --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2"
S32="--cross-layers 3 --hist-layers 2 --fp32-head --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2"
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $K $SSL --seed 101 --out runs/nn-150 > runs/nn-150.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $K $S32 --seed 102 --out runs/nn-151 > runs/nn-151.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/train_nn.py $ALL $K $SSL --distill-anneal-to 0.25 --seed 101 --out runs/nn-152 > runs/nn-152.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/train_nn.py $ALL $K $S32 --distill-anneal-to 0.25 --seed 102 --out runs/nn-153 > runs/nn-153.log 2>&1 &
wait
for r in nn-150 nn-151 nn-152 nn-153; do echo "GEN8 $r $(grep -o '"snap_val": [0-9.]*' runs/$r/run.json) $(grep -o '"best_val": [0-9.]*' runs/$r/run.json)"; done
echo GEN8_DONE
