# Session 8 (2×4090, Sweden): teacher-2 = z-average of the nn-55 and nn-56 relevance logits on every train chunk
# (val of the pair 0.38877 vs teacher4 0.38707), one model per GPU.
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "^BOOT_EXIT=0" runs/build_all.log 2>/dev/null; do sleep 30; done
SPLITS=$(for d in data/compact/train_*_*; do printf -- "--score-split %s " "$d"; done)
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/rescore_nn.py --run runs/nn-55 --skip-test $SPLITS --out runs/nn-55-oof > runs/nn-55-oof.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/rescore_nn.py --run runs/nn-56 --skip-test $SPLITS --out runs/nn-56-oof > runs/nn-56-oof.log 2>&1 &
wait
CHUNKS=$(for d in data/compact/train_*_*; do printf -- "--split %s " "$d"; done)
.venv/bin/python -I scripts/make_teacher.py $CHUNKS --run runs/nn-55-oof --run runs/nn-56-oof --out runs/teacher2 > runs/teacher2.log 2>&1
echo TEACHER2_DONE
