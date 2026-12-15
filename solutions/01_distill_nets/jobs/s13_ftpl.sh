# Session 13 (2026-11-06): transductive fine-tune of the 7 blend-21-g5t5 members: each model is fine-tuned
# on 4 of 5 val folds + all test feeds with soft pseudo-labels of blend-21-g5t5 (scripts/finetune_val.py; +0.0005…0.002 per
# model in sessions 2–4, never tried on distilled models). Out-of-fold val scores → honest blend check. 2 lanes on one 4090.
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "^BOOT_EXIT=0" runs/build_all.log 2>/dev/null; do sleep 30; done
until [ -f runs/UPLOAD_DONE ]; do sleep 30; done
lane() { for r in "$@"; do
  .venv/bin/python -I scripts/finetune_val.py --run runs/$r --teacher runs/blend-21-g5t5 --amp fp16 --out runs/$r-ftpl > runs/$r-ftpl.log 2>&1
  echo "FTPL $r exit $?"; done; }
lane nn-137 nn-134 nn-132 nn-120 &
lane nn-121 nn-135 nn-130 &
wait
echo FTPL_DONE
