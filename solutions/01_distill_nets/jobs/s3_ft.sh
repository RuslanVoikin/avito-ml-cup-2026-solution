# Pseudo-label fine-tunes (teacher blend-07) as soon as nn-10 / nn-11 are done.
set -x
mkdir -p runs
source scripts/remote_env.sh
F=".venv/bin/python -I scripts/finetune_val.py --teacher runs/blend-07 --epochs 2"
for pair in "NN10_DONE:nn-10" "NN11_DONE:nn-11"; do
    IFS=: read -r marker run <<< "$pair"
    while ! grep -q "^$marker" runs/s3_gpu-job.log 2>/dev/null; do sleep 30; done
    $F --run "runs/$run" --out "runs/$run-ftpl" > "runs/$run-ftpl.log" 2>&1
done
echo S3FT_DONE
