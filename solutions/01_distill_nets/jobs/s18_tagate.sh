# Session 18 gate (2026-11-10 19:00 UTC): FEEDBACK PREDICTION (ARGUS, arXiv 2507.15994), --type-aux 0.5: an extra
# history-encoder pass hides the event type / source of 15 % of the history events and a linear head predicts the hidden
# type (view / contact / ...) from the item and its context — training signal about contacts from all history events.
# Treatments ta-t2 / ta-t3 (in parallel on GPU 1 after the d256 run), same small recipe / teacher-10 / seeds as the
# controls hg-c2 / hg-c3. Skipped when less than 80 min remain before the 10:00 UTC finalizer deadline (moved from 05:30).
# PRE-REGISTERED: adopt if ta-t{2,3} - hg-c{2,3} > 0 on both seeds by snap_val and the mean >= +0.0005.
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
C="--epochs 3 --eval-every 8000 --hist-layers 1 --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --ema 0.999 --amp fp16 --fast --distill runs/teacher10 --distill-form softmax --distill-weight 2.0 --end-bias --snap-evals 4"
until grep -q "^SCALE_DONE" runs/s18_scale3.log 2>/dev/null; do sleep 60; done; sleep 30
left=$(( $(date -d "2026-11-11 10:00 UTC" +%s) - $(date +%s) ))
if [ "$left" -ge 4800 ]; then
  CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/train_nn.py $ALL $C --seed 2 --type-aux 0.5 --out runs/ta-t2 > runs/ta-t2.log 2>&1 &
  sleep 120
  CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/train_nn.py $ALL $C --seed 3 --type-aux 0.5 --out runs/ta-t3 > runs/ta-t3.log 2>&1 &
  wait
else
  echo "skip: only $left s before the deadline"
fi
.venv/bin/python - <<'PY'
import json
for s in (2, 3):
    try:
        c = json.load(open(f"runs/hg-c{s}/run.json")); t = json.load(open(f"runs/ta-t{s}/run.json"))
        print(f"seed {s}: control {c['snap_val']:.5f} (b {c['snap_val_b']:.5f}) | feedback {t['snap_val']:.5f} (b {t['snap_val_b']:.5f}) | diff {t['snap_val'] - c['snap_val']:+.5f} (b {t['snap_val_b'] - c['snap_val_b']:+.5f})")
    except Exception as e:
        print("seed", s, "missing", e)
PY
echo TAGATE_DONE
