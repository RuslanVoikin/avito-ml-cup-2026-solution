# Session 7, box 1 after nn-38 / nn-32: does ensemble distillation pay? Teacher = nn-38 (deep 3+2 + fp16 SSL + item
# MLP, 16 epochs; its relevance logits on every train chunk via rescore_nn.py --score-split). Students: nn-09 config
# + item MLP, fp16, 4 epochs (reference without distillation: k05-itemmlp 0.38156 / nn-44 0.38142), weight 1:
# nn-51 softmax-KL teacher transform, nn-52 SDR affine transform (graded labels max(z, 0); arXiv 2109.15285).
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "^NN38_DONE" runs/s7_c-job.log 2>/dev/null; do sleep 60; done
SPLITS=$(for d in data/compact/train_*_*; do printf -- "--score-split %s " "$d"; done)
.venv/bin/python -I scripts/rescore_nn.py --run runs/nn-38 --skip-test $SPLITS --out runs/nn-38-oof > runs/nn-38-oof.log 2>&1
echo TEACHER_DONE
until grep -q "^NN32_DONE" runs/s7_a-job.log 2>/dev/null; do sleep 60; done
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
COMMON="--epochs 4 --eval-every 8000 --hist-layers 1 --seed 2 --ema 0.999 --item-mlp --amp fp16 --distill runs/nn-38-oof"
.venv/bin/python -I scripts/train_nn.py $TRAIN $COMMON --distill-weight 1.0 --distill-form softmax --out runs/nn-51 > runs/nn-51.log 2>&1 &
.venv/bin/python -I scripts/train_nn.py $TRAIN $COMMON --distill-weight 1.0 --distill-form affine --out runs/nn-52 > runs/nn-52.log 2>&1 &
wait
echo NN51_DONE
echo NN52_DONE
