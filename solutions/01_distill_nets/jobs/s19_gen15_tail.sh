#!/bin/bash
# Gen-15 lane rebalancing (2026-11-13 ~04:10 UTC). nn-187 alone on GPU 0 needs ~5.4 h for 12 epochs (not ~3 h), so the
# original GPU 0 lane (nn-187 -> nn-185 deep -> nn-186 wide) would end ~23:00 UTC, after the finalizer deadline (21:00).
# Without touching the running lanes:
#   - empty placeholder dirs runs/nn-188, runs/nn-189 (created with this script's launch) make GPU 1's polish lines exit at
#     once (train_nn.py refuses an existing --out), so GPU 1 is free right after the nn-183 / nn-184 pair;
#   - this script then trains the wide student nn-186 on GPU 1 (log runs/nn-186.gpu1.log; the GPU 0 lane's own nn-186
#     line later exits on the existing dir and only writes its error to runs/nn-186.log);
#   - after the deep student nn-185, it removes the (empty) placeholders and runs the polish pair nn-188 / nn-189 on GPU 0.
# Expected end ≈ 19:00 UTC instead of ≈ 23:00.
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LIMIT=$(date -d "2026-11-13 20:00 UTC" +%s)
done_run() { python3 -c "import json,sys; sys.exit(0 if json.load(open('runs/$1/run.json')).get('snap_val') else 1)" 2>/dev/null; }
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
K="--amp fp16 --ema 0.999 --distill runs/teacher15 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 12 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states"
COMMON="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --hist-mask 0.15 --mask-aux 1.0"
echo "GEN15_TAIL armed (wide -> GPU 1 after the pair, polish -> GPU 0 after deep)" >> runs/s19_markers.log
# 1) the wide student on GPU 1 once the nn-183 (incl. FGE) / nn-184 pair is finished
until { done_run nn-183 && done_run nn-184; } || [ "$(date +%s)" -ge "$LIMIT" ]; do sleep 60; done
sleep 150   # GPU 1's lane hits its placeholder-blocked polish lines (fail at once, + its sleep 60) and exits
if [ ! -e runs/nn-186 ]; then
  CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/train_nn.py $ALL $K --i2v-dir runs/i2v_tables --cross-layers 4 --hist-layers 3 --d 256 $COMMON --drop-path 0.1 --seed 1003 --out runs/nn-186 > runs/nn-186.gpu1.log 2>&1 &
  echo "GEN15_TAIL nn-186 (wide + drop-path) started on GPU 1" >> runs/s19_markers.log
fi
# 2) the polish pair on GPU 0 once the deep student is finished (the GPU 0 lane then exits on runs/nn-186)
until done_run nn-185 || [ "$(date +%s)" -ge "$LIMIT" ]; do sleep 60; done
sleep 150
rmdir runs/nn-188 runs/nn-189 2>/dev/null
if [ -f runs/nn-183/model.pt ] && done_run nn-183 && [ ! -e runs/nn-188 ] && [ ! -e runs/nn-189 ]; then
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $K --i2v-dir runs/i2v_tables --init runs/nn-183 --epochs 2 --lr 1e-4 --seed 1001 --out runs/nn-188 > runs/nn-188.log 2>&1 &
  sleep 60
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $K --i2v-dir runs/i2v_tables --init runs/nn-183 --epochs 2 --lr 1e-4 --polish --seed 1001 --out runs/nn-189 > runs/nn-189.log 2>&1 &
  echo "GEN15_TAIL polish pair nn-188 / nn-189 started on GPU 0" >> runs/s19_markers.log
fi
wait
echo GEN15_TAIL_DONE >> runs/s19_markers.log
