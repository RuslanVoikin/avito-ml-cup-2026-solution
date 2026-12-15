# Session 8 tail: GBDT-informed distillation teacher (diversity: the GBDT family has corr 0.82 with the NN students and
# still adds +0.0004 to their blend). teacher-g = 1.0 · z(teacher-2) + 0.25 · z(out-of-fold GBDT logits, runs/gbdt-oof)
# per feed; nn-84 = the nn-60 recipe (2 + 1, item tower 4× / 3, cross-head 2, w 2, seed 2, 4 ep) distilled from it,
# paired with nn-60 (judge both its own NDCG and its blend gain over the top group). GPU 0 slot B (nn-81 skipped).
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0
until grep -q "^NN81_DONE" runs/s8x_h-job.log 2>/dev/null && grep -q "^GBDT_OOF2_DONE" runs/s8_gbdt2-job.log 2>/dev/null; do sleep 60; done
CHUNKS=$(for d in data/compact/train_*_*; do printf -- "--split %s " "$d"; done)
.venv/bin/python -I scripts/make_teacher.py $CHUNKS --run runs/teacher2 --weight 1.0 --run runs/gbdt-oof --weight 0.25 --out runs/teacher-g > runs/teacher-g.log 2>&1
echo TEACHERG_DONE
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
.venv/bin/python -I scripts/train_nn.py $TRAIN --amp fp16 --ema 0.999 --distill runs/teacher-g --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 4 --hist-layers 1 --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --seed 2 --out runs/nn-84 > runs/nn-84.log 2>&1
echo NN84_DONE
