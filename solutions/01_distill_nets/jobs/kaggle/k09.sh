# Kaggle GPU (T4 x2, fp16) k09 (2026-11-07): HONEST gate of the DBN post-contact negative weighting
# (39 % of train candidates are shown after the feed's last contact; a satisfied user stops → likely unseen negatives).
# teacher-k = z-avg(nn-141, nn-147) rescored here. Students: nn-60 recipe + --end-bias, KD w 2, 3 epochs, --fast,
# --snap-evals 4. Pairs by seed (2, 3): control --post-contact-weight 1.0 vs treatment 0.3.
# PRE-REGISTERED decision metric: snap_val (z-avg of the last 4 evaluations; no checkpoint selection on val), reported
# with its halves a / b. Adopt if treatment − control > 0 for both seeds and the mean ≥ +0.0005 (b not negative).
set -euxo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
SPLITS=$(for d in data/compact/train_*_*; do printf -- "--score-split %s " "$d"; done)
CHUNKS=$(for d in data/compact/train_*_*; do printf -- "--split %s " "$d"; done)
mkdir -p /kaggle/working/runs
CUDA_VISIBLE_DEVICES=0 python scripts/rescore_nn.py --run runs/nn-141 --skip-test --batch-size 128 $SPLITS --out runs/nn-141-tr > /kaggle/working/rescore-nn-141.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python scripts/rescore_nn.py --run runs/nn-147 --skip-test --batch-size 128 $SPLITS --out runs/nn-147-tr > /kaggle/working/rescore-nn-147.log 2>&1 &
wait
grep -h '"val"' runs/nn-141-tr/run.json runs/nn-147-tr/run.json || true
python scripts/make_teacher.py $CHUNKS --run runs/nn-141-tr --run runs/nn-147-tr --out runs/teacherk > /kaggle/working/teacherk.log 2>&1
COMMON="--epochs 3 --eval-every 8000 --hist-layers 1 --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --ema 0.999 --amp fp16 --prefetch --fast --max-minutes 200 --distill runs/teacherk --distill-form softmax --distill-weight 2.0 --end-bias --snap-evals 4"
for seed in 2 3; do
  CUDA_VISIBLE_DEVICES=0 python scripts/train_nn.py $TRAIN $COMMON --seed $seed --post-contact-weight 1.0 --out /kaggle/working/runs/k09-c$seed > /kaggle/working/k09-c$seed.log 2>&1 &
  CUDA_VISIBLE_DEVICES=1 python scripts/train_nn.py $TRAIN $COMMON --seed $seed --post-contact-weight 0.3 --out /kaggle/working/runs/k09-t$seed > /kaggle/working/k09-t$seed.log 2>&1 &
  wait
done
python - <<'PY'
import json
for s in (2, 3):
    c = json.load(open(f"/kaggle/working/runs/k09-c{s}/run.json")); t = json.load(open(f"/kaggle/working/runs/k09-t{s}/run.json"))
    print(f"seed {s}: control snap {c['snap_val']:.5f} (b {c['snap_val_b']:.5f}) | treatment snap {t['snap_val']:.5f} (b {t['snap_val_b']:.5f}) | diff {t['snap_val'] - c['snap_val']:+.5f}")
PY
