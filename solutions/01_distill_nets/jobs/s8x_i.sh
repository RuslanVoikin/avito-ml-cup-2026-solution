# Session 8 tail: nn-82 = the nn-60 recipe (2 + 1, item tower 4× / 3, cross-head 2, teacher-2 w 2, seed 2, 4 ep) with
# the Muon optimizer on the weight matrices (AdamW on embeddings; MuonRec arXiv 2603.00416), paired with nn-60.
# GPU 1 after nn-80.
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=1
until grep -q "^NN80_DONE" runs/s8x_g-job.log 2>/dev/null; do sleep 60; done
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
.venv/bin/python -I scripts/train_nn.py $TRAIN --amp fp16 --ema 0.999 --distill runs/teacher2 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 4 --hist-layers 1 --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --optimizer muon --seed 2 --out runs/nn-82 > runs/nn-82.log 2>&1
echo NN82_DONE
