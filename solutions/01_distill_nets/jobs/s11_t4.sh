# Session 11 night extension (same box, existing credit ≈ +$0.9): teacher-4 gate.
# teacher-4 = z-avg of the best long model of each family across BOTH generations = teacher-3 with its teacher-2
# members upgraded to their teacher-3 twins (nn-77 -> nn-106, nn-85 -> nn-105) + nn-104 (4+3 no SSL, teacher-3):
#   nn-104, nn-105, nn-106 (teacher-3 students) + nn-57, nn-58, nn-63, nn-74, nn-76 (teacher-2 students).
# Students nn-112…115 = the teacher-3 students' recipe (nn-60 + KD w 2 + --fast, seeds 2–5) with --distill runs/teacher4,
# paired by seed with nn-100…103 (teacher-3, mean 0.38952). GPU 0 rescoring starts once nn-105 is done (next to nn-104).
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SPLITS=$(for d in data/compact/train_*_*; do printf -- "--score-split %s " "$d"; done)
done_run() { [ -f runs/$1/run.json ] && grep -q '"best_val"' runs/$1/run.json; }
until done_run nn-105; do sleep 60; done
for r in nn-106 nn-105; do
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/rescore_nn.py --run runs/$r --skip-test $SPLITS --out runs/$r-tr > runs/$r-tr.log 2>&1
  echo "RESCORED $r"
done
until done_run nn-104; do sleep 60; done
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/rescore_nn.py --run runs/nn-104 --skip-test $SPLITS --out runs/nn-104-tr > runs/nn-104-tr.log 2>&1
echo "RESCORED nn-104"
CHUNKS=$(for d in data/compact/train_*_*; do printf -- "--split %s " "$d"; done)
RUNS=$(for r in nn-104 nn-105 nn-106 nn-57 nn-58 nn-63 nn-74 nn-76; do printf -- "--run runs/%s-tr " "$r"; done)
.venv/bin/python -I scripts/make_teacher.py $CHUNKS $RUNS --out runs/teacher4 > runs/teacher4.log 2>&1
for r in nn-104 nn-105 nn-106; do echo "$r $(grep -o '"val": [0-9.]*' runs/$r-tr/run.json | head -1)"; done
echo TEACHER4_DONE
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
R="--amp fp16 --ema 0.999 --eval-every 8000 --epochs 4 --hist-layers 1 --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --distill-weight 2.0 --distill runs/teacher4 --distill-form softmax --fast"
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $R --seed 2 --out runs/nn-112 > runs/nn-112.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $R --seed 3 --out runs/nn-113 > runs/nn-113.log 2>&1 &
until grep -q "^GATES_DONE" runs/s11_gates-job.log 2>/dev/null; do sleep 60; done
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/train_nn.py $ALL $R --seed 4 --out runs/nn-114 > runs/nn-114.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/train_nn.py $ALL $R --seed 5 --out runs/nn-115 > runs/nn-115.log 2>&1 &
wait
echo T4_DONE
