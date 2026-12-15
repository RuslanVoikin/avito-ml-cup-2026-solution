# Session 10 gate: teacher-3 = z-average of the 7 blend-15 NN members (nn-57, 58, 63, 74, 76, 77, 85; val group 0.3925 vs
# teacher-2 0.38877) on every train chunk: rescore each checkpoint on the 8 chunks (4 lanes, 2 per GPU), then make_teacher.
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "^BOOT_EXIT=0" runs/build_all.log 2>/dev/null; do sleep 30; done
until [ -f runs/UPLOAD_DONE ]; do sleep 30; done
SPLITS=$(for d in data/compact/train_*_*; do printf -- "--score-split %s " "$d"; done)
lane() { gpu=$1; shift; for r in "$@"; do CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -I scripts/rescore_nn.py --run runs/$r --skip-test $SPLITS --out runs/$r-tr > runs/$r-tr.log 2>&1; echo "RESCORED $r"; done; }
lane 0 nn-57 nn-76 &
lane 0 nn-63 nn-85 &
lane 1 nn-58 nn-74 &
lane 1 nn-77 &
wait
CHUNKS=$(for d in data/compact/train_*_*; do printf -- "--split %s " "$d"; done)
RUNS=$(for r in nn-57 nn-58 nn-63 nn-74 nn-76 nn-77 nn-85; do printf -- "--run runs/%s-tr " "$r"; done)
.venv/bin/python -I scripts/make_teacher.py $CHUNKS $RUNS --out runs/teacher3 > runs/teacher3.log 2>&1
for r in nn-57 nn-58 nn-63 nn-74 nn-76 nn-77 nn-85; do echo "$r $(grep -o '"val": [0-9.]*' runs/$r-tr/run.json | head -1)"; done
echo TEACHER3_DONE
