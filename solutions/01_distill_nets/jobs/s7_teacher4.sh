# Session 7, box 1: ensemble teacher for distillation = z-average of nn-38, nn-32, nn-31, nn-30 relevance logits on
# every train chunk (nn-38's are in runs/nn-38-oof). Runs next to the students (small batch to leave GPU memory).
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SPLITS=$(for d in data/compact/train_*_*; do printf -- "--score-split %s " "$d"; done)
for r in runs/nn-32 runs/k06/nn-31 runs/k06/nn-30; do
    .venv/bin/python -I scripts/rescore_nn.py --run $r --skip-test --batch-size 128 $SPLITS --out runs/$(basename $r)-oof > runs/$(basename $r)-oof.log 2>&1
done
CHUNKS=$(for d in data/compact/train_*_*; do printf -- "--split %s " "$d"; done)
.venv/bin/python -I scripts/make_teacher.py $CHUNKS --run runs/nn-38-oof --run runs/nn-32-oof --run runs/nn-31-oof --run runs/nn-30-oof --out runs/teacher4 > runs/teacher4.log 2>&1
echo TEACHER4_DONE
