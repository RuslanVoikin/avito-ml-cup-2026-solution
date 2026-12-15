# Session 7 phase 1, slot A continued (after nn-34; replaces s7_p1c.sh): nn-39 = clean self-supervised history
# with the fp32 InfoNCE fix (--hist-mask 0.15 --mask-aux 1.0; before the fix the 4090 computed it in bf16; k01 on
# the T4 in fp16: 0.38104), then nn-37 = the same + sequence-level contrastive SSL (--hist-cl 0.2). 4 epochs each,
# nn-09 config.
set -x
mkdir -p runs
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "^NN34_DONE" runs/s7_p1a-job.log 2>/dev/null; do sleep 60; done
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
COMMON="--epochs 4 --eval-every 8000 --hist-layers 1 --seed 2 --ema 0.999"
.venv/bin/python -I scripts/train_nn.py $TRAIN $COMMON --hist-mask 0.15 --mask-aux 1.0 --out runs/nn-39 > runs/nn-39.log 2>&1
echo NN39_DONE
.venv/bin/python -I scripts/train_nn.py $TRAIN $COMMON --hist-mask 0.15 --mask-aux 1.0 --hist-cl 0.2 --out runs/nn-37 > runs/nn-37.log 2>&1
echo NN37_DONE
