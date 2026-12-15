# Kaggle GPU (T4 x2, fp16) k10 (2026-11-07): HONEST gate of mixing the randomized val impressions into training
# (CausE / DUB idea: a small uniform dataset next to the large biased one). The EVEN val feeds (val_a, 7.2K feeds, labels
# only, no position nuisance, no KD) join every epoch 8 times (≈ 2 % of the updates); judged ONLY on val_b (odd feeds).
# Identical to k09's control arm otherwise (teacher-k = z-avg nn-141 + nn-147 rescored here, nn-60 recipe + --end-bias,
# KD w 2, 3 ep, --fast, --snap-evals 4, seeds 2 / 3) → paired with k09-c2 / k09-c3.
# PRE-REGISTERED: adopt if snap_val_b(treatment) − snap_val_b(k09 control) > 0 for both seeds and the mean ≥ +0.0005.
set -euxo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
SPLITS=$(for d in data/compact/train_*_*; do printf -- "--score-split %s " "$d"; done)
CHUNKS=$(for d in data/compact/train_*_*; do printf -- "--split %s " "$d"; done)
mkdir -p /kaggle/working/runs
CUDA_VISIBLE_DEVICES=0 python scripts/rescore_nn.py --run runs/nn-141 --skip-test --batch-size 128 $SPLITS --out runs/nn-141-tr > /kaggle/working/rescore-nn-141.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python scripts/rescore_nn.py --run runs/nn-147 --skip-test --batch-size 128 $SPLITS --out runs/nn-147-tr > /kaggle/working/rescore-nn-147.log 2>&1 &
wait
python scripts/make_teacher.py $CHUNKS --run runs/nn-141-tr --run runs/nn-147-tr --out runs/teacherk > /kaggle/working/teacherk.log 2>&1
COMMON="--epochs 3 --eval-every 8000 --hist-layers 1 --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --ema 0.999 --amp fp16 --prefetch --fast --max-minutes 200 --distill runs/teacherk --distill-form softmax --distill-weight 2.0 --end-bias --snap-evals 4 --mix-val-even 8"
CUDA_VISIBLE_DEVICES=0 python scripts/train_nn.py $TRAIN $COMMON --seed 2 --out /kaggle/working/runs/k10-m2 > /kaggle/working/k10-m2.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python scripts/train_nn.py $TRAIN $COMMON --seed 3 --out /kaggle/working/runs/k10-m3 > /kaggle/working/k10-m3.log 2>&1 &
wait
python - <<'PY'
import json
for s in (2, 3):
    t = json.load(open(f"/kaggle/working/runs/k10-m{s}/run.json"))
    print(f"seed {s}: mixed-val snap_val_b {t['snap_val_b']:.5f} (snap_val {t['snap_val']:.5f}, includes trained val_a)")
PY
