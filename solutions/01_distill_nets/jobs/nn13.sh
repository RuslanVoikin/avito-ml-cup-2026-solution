# nn-13: nn-09 config (hist 1, EMA 0.999, seed 2) + density-matched window popularity inputs (c3, all windows),
# then its pseudo-label fine-tune. Waits for the c3 features and for CatBoost to free the GPU.
set -x
mkdir -p runs
source scripts/remote_env.sh
while ! grep -q "^C3_BUILT" runs/c3-job.log 2>/dev/null; do sleep 30; done
while ! grep -q "^CB1_DONE" runs/cb1-job.log 2>/dev/null; do sleep 30; done
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
.venv/bin/python -I scripts/train_nn.py $TRAIN --epochs 4 --eval-every 8000 --hist-layers 1 --seed 2 --ema 0.999 --pop3 all --out runs/nn-13 > runs/nn-13.log 2>&1
echo NN13_DONE
.venv/bin/python -I scripts/finetune_val.py --teacher runs/blend-07 --epochs 2 --run runs/nn-13 --out runs/nn-13-ftpl > runs/nn-13-ftpl.log 2>&1
echo NN13FT_DONE
