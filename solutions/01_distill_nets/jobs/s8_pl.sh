# Session 8, GPU 1 from the boot: PL fine-tunes of the distilled students on val folds + test feeds with soft labels
# from blend-12-post (clean, val 0.38975 vs 0.3879 for the students: the stronger teacher the old ftpl gains needed).
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "^BOOT_EXIT=0" runs/build_all.log 2>/dev/null; do sleep 30; done
.venv/bin/python -c "import numpy as np; np.save('runs/blend-12-post/test_scores.npy', np.load('runs/blend-12-post/test_scores16.npy').astype(np.float32))"
for r in nn-56 nn-55; do
    CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/finetune_val.py --run runs/$r --teacher runs/blend-12-post --amp fp16 --out runs/$r-ftpl > runs/$r-ftpl.log 2>&1
done
echo PL_DONE
