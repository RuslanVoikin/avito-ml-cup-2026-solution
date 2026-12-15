# Session 5, slot B: recency fine-tunes of nn-23 (lr 1e-4, one pass): the last 3 train days (closest to val/test)
# vs the first 3 days (control: the same amount of extra training on old feeds); then d192 (6 heads, lr 7e-4,
# fp32 head) for 8 epochs → with nn-24 a 128 / 192 / 256 width trend at the nn-19 budget.
set -x
mkdir -p runs
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "^BOOT_EXIT=" runs/build_all.log 2>/dev/null; do sleep 30; done
grep -q "^BOOT_EXIT=0" runs/build_all.log || exit 1
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
FT="--init runs/nn-23 --epochs 1 --lr 1e-4 --eval-every 1000 --seed 2 --ema 0.999"
.venv/bin/python -I scripts/train_nn.py $TRAIN $FT --since 2026-09-17 --out runs/nn-23-r3 > runs/nn-23-r3.log 2>&1
echo R3_DONE
.venv/bin/python -I scripts/train_nn.py $TRAIN $FT --since 2026-09-06 --until 2026-09-09 --out runs/nn-23-o3 > runs/nn-23-o3.log 2>&1
echo O3_DONE
.venv/bin/python -I scripts/train_nn.py $TRAIN --epochs 8 --eval-every 8000 --d 192 --heads 6 --lr 7e-4 --fp32-head --hist-layers 1 --seed 2 --ema 0.999 --out runs/nn-25 > runs/nn-25.log 2>&1
echo NN25_DONE
