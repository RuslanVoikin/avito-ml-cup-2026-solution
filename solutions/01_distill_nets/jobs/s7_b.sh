# Session 7, slot B: pseudo-label fine-tunes of the 12-epoch k06 models with the blend-10 teacher (val folds + test
# PL; finetune_val.py, lr 1e-4, 2 epochs); needs runs/nn-30, runs/nn-31 and runs/blend-10 pushed to the box.
set -x
mkdir -p runs
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "^BOOT_EXIT=" runs/build_all.log 2>/dev/null; do sleep 30; done
grep -q "^BOOT_EXIT=0" runs/build_all.log || exit 1
for r in nn-30 nn-31; do
    .venv/bin/python -I scripts/finetune_val.py --run runs/$r --teacher runs/blend-10 --epochs 2 --out runs/$r-ftpl > runs/$r-ftpl.log 2>&1
    echo "${r}_FTPL_DONE"
done
echo S7B_DONE
