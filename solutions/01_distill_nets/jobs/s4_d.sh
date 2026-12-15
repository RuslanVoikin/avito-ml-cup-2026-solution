# Session 4, queue D (after queue B, whose nn-17 / nn-22 were skipped): sim-bias and time-context runs moved
# here (queue A skipped them), each followed by its pseudo-label fine-tune if val >= 0.3790.
set -x
mkdir -p runs
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while ! grep -q "^NN22_DONE" runs/s4_b-job.log 2>/dev/null; do sleep 30; done
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
NN=".venv/bin/python -I scripts/train_nn.py $TRAIN --epochs 4 --eval-every 8000 --hist-layers 1 --seed 2 --ema 0.999"
for pair in "nn-16:--sim-bias" "nn-18:--time-context"; do
    IFS=: read -r run flag <<< "$pair"
    rmdir "runs/$run" 2>/dev/null  # empty placeholder that made queue A skip this run
    $NN $flag --out "runs/$run" > "runs/$run.log" 2>&1
    echo "D_${run}_DONE"
    val=$(python3 -I -c "import json; print(json.load(open('runs/$run/run.json')).get('best_val', 0))" 2>/dev/null || echo 0)
    if python3 -I -c "import sys; sys.exit(0 if float('$val') >= 0.3790 else 1)"; then
        while [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -lt 6000 ]; do sleep 60; done
        .venv/bin/python -I scripts/finetune_val.py --teacher runs/blend-07 --epochs 2 --run "runs/$run" --out "runs/$run-ftpl" > "runs/$run-ftpl.log" 2>&1
    fi
done
echo S4D_DONE
