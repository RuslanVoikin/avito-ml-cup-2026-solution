# Session 18 (2026-11-10 19:05 UTC, agreed to run until ~10:00 UTC): GPU 1 after the d256 run and the feedback gate.
# Depth point nn-163 (d192 5+4 SSL, same 12-ep recipe / teacher-10 as nn-159) unless jobs/s18_i2vpast.sh already runs it
# on GPU 0 (CHOICE depth), and only when it can end before ~09:45 UTC (start no later than 04:15 UTC).
# PRE-REGISTERED (as in the scale jobs): depth worth scaling further if snap_val >= nn-159 + 0.0007.
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
K="--amp fp16 --ema 0.999 --distill runs/teacher10 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 12 --fast --end-bias --snap-evals 6"
ARCH="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --hist-mask 0.15 --mask-aux 1.0"
until grep -q "^TAGATE_DONE" runs/s18_tagate.log 2>/dev/null; do sleep 60; done
until grep -q "^CHOICE" runs/s18_i2vpast.log 2>/dev/null; do sleep 60; done
if grep -q "^CHOICE depth" runs/s18_i2vpast.log; then
  echo "skip: nn-163 runs on GPU 0"
elif [ "$(date +%s)" -gt "$(date -d "2026-11-11 04:15 UTC" +%s)" ]; then
  echo "skip: too late for a 12-epoch run before 10:00 UTC"
else
  sleep 30
  CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/train_nn.py $ALL $K $ARCH --cross-layers 5 --hist-layers 4 --d 192 --seed 302 --out runs/nn-163 > runs/nn-163.log 2>&1
fi
echo GPU1TAIL_DONE
