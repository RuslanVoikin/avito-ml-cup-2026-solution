# Kaggle GPU (T4 x2, fp16) k12 (2026-11-07): HONEST gate of the distillation TEMPERATURE (never tested: nn-65 was skipped).
# Our teacher = feed-z-scored logits (sd 1), T 1 so far. T 0.5 sharpens the teacher (focus on its top = where NDCG
# discounts least); T 2 softens it (transfers the order of the mid / low ranks; the positive's median rank is 9 of ~84).
# Identical to k09's control arm otherwise (teacher-k = z-avg(nn-141, nn-147), nn-60 recipe + --end-bias, KD w 2,
# 3 epochs, --fast, --snap-evals 4) → paired with k09-c2 (snap 0.39057, b 0.38715) / k09-c3 (snap 0.39069, b 0.38829).
# PRE-REGISTERED (as k09): adopt a temperature if treatment − control > 0 on both seeds and the mean ≥ +0.0005
# (b not negative); otherwise T 1 stays.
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
COMMON="--epochs 3 --eval-every 8000 --hist-layers 1 --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --ema 0.999 --amp fp16 --prefetch --fast --max-minutes 200 --distill runs/teacherk --distill-form softmax --distill-weight 2.0 --end-bias --snap-evals 4"
for seed in 2 3; do
  CUDA_VISIBLE_DEVICES=0 python scripts/train_nn.py $TRAIN $COMMON --seed $seed --distill-temp 0.5 --out /kaggle/working/runs/k12-t05s$seed > /kaggle/working/k12-t05s$seed.log 2>&1 &
  CUDA_VISIBLE_DEVICES=1 python scripts/train_nn.py $TRAIN $COMMON --seed $seed --distill-temp 2.0 --out /kaggle/working/runs/k12-t2s$seed > /kaggle/working/k12-t2s$seed.log 2>&1 &
  wait
done
python - <<'PY'
import json
ctrl = {2: (0.39057, 0.38715), 3: (0.39069, 0.38829)}  # k09-c2 / k09-c3 (snap_val, snap_val_b)
for arm in ("t05", "t2"):
    for s in (2, 3):
        t = json.load(open(f"/kaggle/working/runs/k12-{arm}s{s}/run.json"))
        print(f"{arm} seed {s}: snap {t['snap_val']:.5f} (a {t['snap_val_a']:.5f} / b {t['snap_val_b']:.5f}) "
              f"diff {t['snap_val'] - ctrl[s][0]:+.5f} (b {t['snap_val_b'] - ctrl[s][1]:+.5f})")
PY
