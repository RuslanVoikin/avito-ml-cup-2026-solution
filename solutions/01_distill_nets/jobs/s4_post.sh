# Session 4 post-processing, next to queues A and B: every new NN that finishes with val >= 0.3790
# (nn-09 fp32 is 0.37942) gets the pseudo-label fine-tune (teacher blend-07) right away. Then the box
# is held busy for the idle watchdog until runs/RELEASE appears (at most 2 h), so the final blend and
# the backup can be done by hand before the instance is destroyed.
set -x
mkdir -p runs
source scripts/remote_env.sh
F=".venv/bin/python -I scripts/finetune_val.py --teacher runs/blend-07 --epochs 2"
pending="s4_a:NN14_DONE:nn-14 s4_b:NN19_DONE:nn-19 s4_a:NN21_DONE:nn-21 s4_b:NN15_DONE:nn-15 s4_a:NN16_DONE:nn-16
         s4_b:NN17_DONE:nn-17 s4_a:NN18_DONE:nn-18 s4_a:NN20_DONE:nn-20 s4_b:NN22_DONE:nn-22"
while [ -n "$pending" ]; do
    left=""
    for item in $pending; do
        IFS=: read -r queue marker run <<< "$item"
        if ! grep -q "^$marker" "runs/$queue-job.log" 2>/dev/null; then
            left="$left $item"
            continue
        fi
        val=$(python3 -I -c "import json; print(json.load(open('runs/$run/run.json')).get('best_val', 0))" 2>/dev/null || echo 0)
        if python3 -I -c "import sys; sys.exit(0 if float('$val') >= 0.3790 else 1)"; then
            # Two trainings can hold most of the 24 GB: wait for room (val + test splits need ~3 GB).
            while [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -lt 6000 ]; do sleep 60; done
            $F --run "runs/$run" --out "runs/$run-ftpl" > "runs/$run-ftpl.log" 2>&1
            echo "POST_FT $run val=$val"
        else
            echo "POST_SKIP $run val=$val"
        fi
    done
    pending=$(echo $left)
    if [ -n "$pending" ]; then sleep 60; fi
done
echo S4POST_DONE
for _ in $(seq 1 120); do
    if [ -f runs/RELEASE ]; then break; fi
    sleep 60
done
echo S4HOLD_RELEASED
