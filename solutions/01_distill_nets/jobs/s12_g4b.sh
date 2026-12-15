# Session 12, generation 4b (2026-11-05 13:40 MSK): the KD-w4 generation 4 (nn-118 / 119 / 120: singles +0.0002…0.0011
# over their gen-3 twins) does NOT lift the ensemble (trio + post 0.39410 vs gen-3 trio 0.39434): w 4 students copy
# teacher-4s (= the gen-3 trio) → diversity lost. The automatic w-8 generation 5 is cancelled. Instead long students of
# teacher-4s at KD w 2 (the gen-3 trio was trained at w 2 and its ensemble beat its teacher by +0.0008):
#   nn-130 3+2 seed 61 (GPU 0 now, next to the gate nn-123), nn-131 4+3 seed 62 (GPU 0 after nn-123),
#   nn-132 small d 192 seed 63 (GPU 1 after the gate nn-125).
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
done_run() { [ -f runs/$1/run.json ] && grep -q '"best_val"' runs/$1/run.json; }
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
K="--amp fp16 --ema 0.999 --distill runs/teacher4s --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 16 --fast"
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $K --cross-layers 3 --hist-layers 2 --fp32-head --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --seed 61 --out runs/nn-130 > runs/nn-130.log 2>&1 &
( until done_run nn-123; do sleep 60; done
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $K --cross-layers 4 --hist-layers 3 --fp32-head --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --seed 62 --out runs/nn-131 > runs/nn-131.log 2>&1 ) &
( until done_run nn-125; do sleep 60; done
  CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/train_nn.py $ALL $K --hist-layers 1 --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --d 192 --seed 63 --out runs/nn-132 > runs/nn-132.log 2>&1 ) &
wait
echo G4B_DONE
