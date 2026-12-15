# Pseudo-label fine-tuning (val folds + test soft labels from blend-05) for nn-06 (after it ends) and nn-02.
set -x
mkdir -p runs
source scripts/remote_env.sh
while ! grep -q NN05_DONE runs/nn05-job.log 2>/dev/null; do sleep 30; done
F=".venv/bin/python -I scripts/finetune_val.py --teacher runs/blend-05 --epochs 2"
$F --run runs/nn-06 --out runs/nn-06-ftpl > runs/nn-06-ftpl.log 2>&1
$F --run runs/nn-02 --out runs/nn-02-ftpl > runs/nn-02-ftpl.log 2>&1
echo FTPL1_DONE
