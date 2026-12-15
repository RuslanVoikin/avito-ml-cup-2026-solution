# Session 7 phase 2, slot A (after nn-37): nn-32 = the confirmed base (depth 3 cross + 2 history layers, fp32 head,
# self-supervised history --hist-mask 0.15 --mask-aux 1.0, now with the fp32 InfoNCE) for 12 epochs, seed 5, plus
# the options in jobs/s7_options.txt (one line, decided from the 4-epoch tests: k05 item-MLP / lr, phase 1).
set -x
mkdir -p runs
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "^NN37_DONE" runs/s7_p1d-job.log 2>/dev/null; do sleep 60; done
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
EXTRA=$(cat jobs/s7_options.txt)
.venv/bin/python -I scripts/train_nn.py $TRAIN --epochs 12 --eval-every 8000 --cross-layers 3 --hist-layers 2 --fp32-head --hist-mask 0.15 --mask-aux 1.0 --seed 5 --ema 0.999 $EXTRA --out runs/nn-32 > runs/nn-32.log 2>&1
echo NN32_DONE
