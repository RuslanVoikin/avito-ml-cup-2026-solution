# Session 8 night, GPU 1 (free after nn-82): nn-86 = the best confirmed recipe at full scale: depth 4 + 3, fp32 head,
# decoupled fp16 SSL (--mask-separate; nn-76 +0.0005 over no SSL), item tower 4× / 3, cross-head 2, width 192 (+0.0007
# on the small student), teacher-2 at weight 2, Muon (nn-82 +0.0003, faster early), 14 epochs, seed 15.
# Must end before the host's expiry (2026-11-04 07:00 MSK): ≈ 8 h → ≈ 02:30 MSK.
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=1
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
.venv/bin/python -I scripts/train_nn.py $TRAIN --amp fp16 --ema 0.999 --distill runs/teacher2 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 14 --cross-layers 4 --hist-layers 3 --fp32-head --hist-mask 0.15 --mask-aux 1.0 --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --d 192 --optimizer muon --seed 15 --out runs/nn-86 > runs/nn-86.log 2>&1
echo NN86_DONE
