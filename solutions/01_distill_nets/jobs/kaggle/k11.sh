# Kaggle GPU (T4 x2, fp16) k11 (2026-11-07): time context (hour MSK + weekend embeddings, --time-context) for the WEEKEND public
# (public = Saturday + Sunday morning; train has 4 weekend days; val is weekdays only, so val can only show 'no harm').
# Identical to k09's control arm otherwise → paired with k09-c2 / k09-c3 on val, and the 4-ep students go to a
# paired PUBLIC probe (k09-c2 vs k11-tc2) — the only place a weekend effect can show.
# PRE-REGISTERED: proceed to the public probe if snap_val(treatment) − snap_val(control) ≥ −0.0003 on both seeds.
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
COMMON="--epochs 3 --eval-every 8000 --hist-layers 1 --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --ema 0.999 --amp fp16 --prefetch --fast --max-minutes 200 --distill runs/teacherk --distill-form softmax --distill-weight 2.0 --end-bias --snap-evals 4 --time-context"
CUDA_VISIBLE_DEVICES=0 python scripts/train_nn.py $TRAIN $COMMON --seed 2 --out /kaggle/working/runs/k11-tc2 > /kaggle/working/k11-tc2.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python scripts/train_nn.py $TRAIN $COMMON --seed 3 --out /kaggle/working/runs/k11-tc3 > /kaggle/working/k11-tc3.log 2>&1 &
wait
python - <<'PY'
import json
for s in (2, 3):
    t = json.load(open(f"/kaggle/working/runs/k11-tc{s}/run.json"))
    print(f"seed {s}: time-context snap_val_b {t['snap_val_b']:.5f} (snap_val {t['snap_val']:.5f})")
PY
