# Session 13, variant 2: the default fine-tune (lr 1e-4) HURTS the distilled models out of fold (nn-121 0.39267 → 0.39245,
# nn-137 0.39321 → 0.39220). Gentler: lr 2e-5, pseudo-label weight 1.0 (test feeds count as much as the val folds).
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for r in nn-137 nn-121; do
  .venv/bin/python -I scripts/finetune_val.py --run runs/$r --teacher runs/blend-21-g5t5 --amp fp16 --lr 2e-5 --pl-weight 1.0 --out runs/$r-ftpl2 > runs/$r-ftpl2.log 2>&1 &
done
wait
for r in nn-137 nn-121; do echo "FTPL2 $r: $(grep -h 'fine-tuned' runs/$r-ftpl2.log | tail -1 | cut -c1-200)"; done
echo FTPL2_DONE
