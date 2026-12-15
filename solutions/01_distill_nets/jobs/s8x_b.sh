# Session 8 extension, GPU 1 slot A after nn-71: nn-75 = depth 4 + 3, fp32 head, item tower 4× / 3, cross-head 2,
# teacher-2 at weight 2, NO SSL, 12 ep, seed 10 (paired with nn-76 = the same + decoupled SSL): does SSL still pay
# for a big distilled student (nn-64w: −0.0042 on the small one), and does decoupling fix it?
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=1
until grep -q "^NN71_DONE" runs/s8_w2b-job.log 2>/dev/null; do sleep 60; done
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
.venv/bin/python -I scripts/train_nn.py $TRAIN --amp fp16 --ema 0.999 --distill runs/teacher2 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 12 --cross-layers 4 --hist-layers 3 --fp32-head --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --seed 10 --out runs/nn-75 > runs/nn-75.log 2>&1
echo NN75_DONE
