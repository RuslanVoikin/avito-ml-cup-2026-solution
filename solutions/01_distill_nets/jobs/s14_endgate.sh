# Session 14 gate (2026-11-06 ~15:45 MSK): train-only END-OF-FEED bias (train logs end soon after a contact: CTR of the
# last / third-from-last item 18.2 % / 17.5 % vs ≈ 2 % mid-feed; 10.5 % of train positives are the last item). 4-ep
# nn-60-recipe students of teacher-6 (KD w 2), seeds 2 / 3: GPU 0 control nn-142 / nn-144, GPU 1 --end-bias nn-143 / nn-145.
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
R="--amp fp16 --ema 0.999 --eval-every 8000 --epochs 4 --hist-layers 1 --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --distill runs/teacher6 --distill-form softmax --distill-weight 2.0 --fast"
( CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $R --seed 2 --out runs/nn-142 > runs/nn-142.log 2>&1
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $R --seed 3 --out runs/nn-144 > runs/nn-144.log 2>&1 ) &
( CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/train_nn.py $ALL $R --end-bias --seed 2 --out runs/nn-143 > runs/nn-143.log 2>&1
  CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/train_nn.py $ALL $R --end-bias --seed 3 --out runs/nn-145 > runs/nn-145.log 2>&1 ) &
wait
for r in nn-142 nn-143 nn-144 nn-145; do echo "GATE $r $(grep -o '"best_val": [0-9.]*' runs/$r/run.json)"; done
echo ENDGATE_DONE
