# Pseudo-label fine-tunes with teacher blend-07, each as soon as its base model is done.
set -x
mkdir -p runs
source scripts/remote_env.sh
F=".venv/bin/python -I scripts/finetune_val.py --teacher runs/blend-07 --epochs 2"
for pair in "nn07-job:NN07_DONE:nn-07" "nn08-job:NN08_DONE:nn-08" "nn09-job:NN09_DONE:nn-09"; do
    IFS=: read -r log marker run <<< "$pair"
    while ! grep -q "$marker" "runs/$log.log" 2>/dev/null; do sleep 30; done
    $F --run "runs/$run" --out "runs/$run-ftpl" > "runs/$run-ftpl.log" 2>&1
done
echo FTPL2_DONE
