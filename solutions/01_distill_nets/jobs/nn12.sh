# nn-12: nn-09 config (hist 1, EMA 0.999, seed 2) with f1-f3 moved to a train-only nuisance tower,
# then its pseudo-label fine-tune. Starts after nn-11 (DONE marker of the s3 GPU queue).
set -x
mkdir -p runs
source scripts/remote_env.sh
while ! grep -q "^NN11_DONE" runs/s3_gpu-job.log 2>/dev/null; do sleep 30; done
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
.venv/bin/python -I scripts/train_nn.py $TRAIN --epochs 4 --eval-every 8000 --hist-layers 1 --seed 2 --ema 0.999 --nuisance-f 1,2,3 --out runs/nn-12 > runs/nn-12.log 2>&1
echo NN12_DONE
.venv/bin/python -I scripts/finetune_val.py --teacher runs/blend-07 --epochs 2 --run runs/nn-12 --out runs/nn-12-ftpl > runs/nn-12-ftpl.log 2>&1
echo NN12FT_DONE
