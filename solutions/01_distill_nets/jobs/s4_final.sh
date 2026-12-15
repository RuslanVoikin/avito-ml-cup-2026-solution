# Session 4 final fine-tunes, after nn-23 (queue C) and queue D: pseudo-labels from blend-07 hurt the strong
# 8-epoch model (nn-19 0.38276 → 0.38159: the teacher is weaker than the student). Try val folds only, and a
# teacher made of the new models (z-average of nn-19 and nn-23).
set -x
mkdir -p runs
source scripts/remote_env.sh
while ! grep -q "^NN23_DONE" runs/s4_c-job.log 2>/dev/null; do sleep 30; done
while ! grep -q "^S4D_DONE" runs/s4_d-job.log 2>/dev/null; do sleep 30; done
.venv/bin/python -I scripts/blend.py runs/nn-19 runs/nn-23 --method groups --out runs/teacher-s4 > runs/teacher-s4.log 2>&1
F=".venv/bin/python -I scripts/finetune_val.py --epochs 2"
for run in nn-19 nn-23; do
    $F --run "runs/$run" --out "runs/$run-ft" > "runs/$run-ft.log" 2>&1
    echo "FINAL_FT $run"
    $F --run "runs/$run" --teacher runs/teacher-s4 --out "runs/$run-ftpl2" > "runs/$run-ftpl2.log" 2>&1
    echo "FINAL_FTPL2 $run"
done
echo S4FINAL_DONE
