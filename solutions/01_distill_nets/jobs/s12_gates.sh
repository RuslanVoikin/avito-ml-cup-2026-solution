# Session 12 gates for generation 5's recipe: 4-ep nn-60-recipe students of teacher-4s at KD w 4 (nn-122 / 123) and w 8
# (nn-124 / 125), seeds 2 / 3 → paired with nn-116 / 117 (teacher-4s, w 2: 0.39003 / 0.39166). Each lane starts when a
# long student of its GPU has finished (nn-118 on GPU 0, nn-120 on GPU 1), one gate at a time.
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
done_run() { [ -f runs/$1/run.json ] && grep -q '"best_val"' runs/$1/run.json; }
until grep -q "^TEACHER4S_DONE" runs/s12_teacher-job.log 2>/dev/null; do sleep 30; done
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
R="--amp fp16 --ema 0.999 --eval-every 8000 --epochs 4 --hist-layers 1 --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --distill runs/teacher4s --distill-form softmax --fast"
lane() { gpu=$1; after=$2; w=$3; shift 3; until done_run $after; do sleep 60; done
  for spec in "$@"; do seed=${spec%%:*}; out=${spec##*:}
    CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -I scripts/train_nn.py $ALL $R --distill-weight $w --seed $seed --out runs/$out > runs/$out.log 2>&1
    echo "GATE $out w $w seed $seed done"; done; }
lane 0 nn-118 4.0 2:nn-122 3:nn-123 &
lane 1 nn-120 8.0 2:nn-124 3:nn-125 &
wait
echo GATES_DONE
