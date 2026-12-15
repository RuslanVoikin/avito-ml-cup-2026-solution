# Session 8 tail, GPU 1 slot B after nn-63 (nn-65 skipped): distillation weight 2, paired with nn-60:
# nn-68 3 candidate self-attention layers, nn-69 importance weights of train feeds towards val's (M, H) cells.
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
S="--amp fp16 --ema 0.999 --distill-form softmax --eval-every 8000 --epochs 4 --hist-layers 1 --item-mlp --item-hidden 4 --item-layers 3 --seed 2"

export CUDA_VISIBLE_DEVICES=1
until grep -q "^NN65_DONE" runs/s8_g1-job.log 2>/dev/null; do sleep 60; done
.venv/bin/python -I scripts/train_nn.py $TRAIN $S --distill runs/teacher2 --distill-weight 2.0 --cross-head 2 --self-layers 3 --out runs/nn-68 > runs/nn-68.log 2>&1
echo NN68_DONE
.venv/bin/python -I scripts/train_nn.py $TRAIN $S --distill runs/teacher2 --distill-weight 2.0 --cross-head 2 --reweight-to data/compact/val --out runs/nn-69 > runs/nn-69.log 2>&1
echo NN69_DONE
