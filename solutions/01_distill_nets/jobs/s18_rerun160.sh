# Session 18: nn-160 (d128 + transductive SSL + recency half-life 5 d, seed 202) died of CUDA OOM next to nn-158 at the start.
# Re-run it on GPU 0 as soon as nn-158 has finished (alone on the GPU then). Paired with nn-161 (same seed, no recency).
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until [ -f runs/nn-158/test_scores.npy ] && ! pgrep -f "[t]rain_nn.py.*--out runs/nn-158$" > /dev/null; do sleep 60; done; sleep 60
mv runs/nn-160 runs/nn-160-oom 2>/dev/null; mv runs/nn-160.log runs/nn-160-oom.log 2>/dev/null
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
K="--amp fp16 --ema 0.999 --distill runs/teacher10 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 12 --fast --end-bias --snap-evals 6"
ARCH="--cross-layers 4 --hist-layers 3 --fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --hist-mask 0.15 --mask-aux 1.0"
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $K $ARCH --ssl-extra val,test --recency-halflife 5 --seed 202 --out runs/nn-160 > runs/nn-160.log 2>&1
echo RERUN160_DONE
