# Session 18, overnight (2026-11-10): SCALING CURVE of the SSL student under teacher-10 (12 ep, same recipe as the
# nn-159 control: 4+3, decoupled fp16 SSL, end-bias, KD w 2, no ssl-extra). Compare honest snap_val with nn-159 (d192 4+3).
#   nn-162: d 256, 4+3 (width)  — GPU 0 after jobs/s18_i2vgate.sh
#   nn-163: d 192, 5+4 (depth)  — GPU 1 after jobs/s18_hagegate.sh
# Decision: width / depth worth scaling further if snap_val >= nn-159 + 0.0007.
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
K="--amp fp16 --ema 0.999 --distill runs/teacher10 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 12 --fast --end-bias --snap-evals 6"
ARCH="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --hist-mask 0.15 --mask-aux 1.0"
# strictly after the other session-18 jobs on each GPU (marker files), so nothing ever shares a GPU with a d256 student
( until grep -q "^I2VGATE_DONE" runs/s18_i2vgate.log 2>/dev/null || { [ "$(date +%s)" -gt "$(date -d "2026-11-10 22:00 UTC" +%s)" ] && [ "$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader | wc -l)" = 0 ]; }; do sleep 60; done; sleep 60
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $K $ARCH --cross-layers 4 --hist-layers 3 --d 256 --seed 301 --out runs/nn-162 > runs/nn-162.log 2>&1 ) &
( until grep -q "^HAGEGATE_DONE" runs/s18_hagegate.log 2>/dev/null || { [ "$(date +%s)" -gt "$(date -d "2026-11-10 22:00 UTC" +%s)" ] && [ "$(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader | wc -l)" = 0 ]; }; do sleep 60; done; sleep 60
  CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/train_nn.py $ALL $K $ARCH --cross-layers 5 --hist-layers 4 --d 192 --seed 302 --out runs/nn-163 > runs/nn-163.log 2>&1 ) &
wait
echo SCALE_DONE
