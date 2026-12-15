# Session 7 phase 1, slot A continued (after nn-34): sequence-level contrastive SSL on top of the masked-item SSL
# (--hist-mask 0.15 --mask-aux 1.0 --hist-cl 0.2; CL4SRec / DuoRec style), 4 epochs, nn-09 config.
set -x
mkdir -p runs
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "^NN34_DONE" runs/s7_p1a-job.log 2>/dev/null; do sleep 60; done
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
COMMON="--epochs 4 --eval-every 8000 --hist-layers 1 --seed 2 --ema 0.999"
.venv/bin/python -I scripts/train_nn.py $TRAIN $COMMON --hist-mask 0.15 --mask-aux 1.0 --hist-cl 0.2 --out runs/nn-37 > runs/nn-37.log 2>&1
echo NN37_DONE
