# Session 12 (generation 4): rebuild teacher-4s = z-avg of the gen-3 long students nn-104 / 105 / 106 on every train
# chunk (gate winner 2026-11-05: its 4-ep students +0.0013 over teacher-3's).
# 3 rescoring lanes (nn-104 alone on GPU 0, nn-105 / 106 on GPU 1), then make_teacher.
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "^BOOT_EXIT=0" runs/build_all.log 2>/dev/null; do sleep 30; done
until [ -f runs/UPLOAD_DONE ]; do sleep 30; done
SPLITS=$(for d in data/compact/train_*_*; do printf -- "--score-split %s " "$d"; done)
lane() { gpu=$1; shift; for r in "$@"; do CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -I scripts/rescore_nn.py --run runs/$r --skip-test $SPLITS --out runs/$r-tr > runs/$r-tr.log 2>&1; echo "RESCORED $r"; done; }
lane 0 nn-104 &
lane 1 nn-105 &
lane 1 nn-106 &
wait
CHUNKS=$(for d in data/compact/train_*_*; do printf -- "--split %s " "$d"; done)
.venv/bin/python -I scripts/make_teacher.py $CHUNKS --run runs/nn-104-tr --run runs/nn-105-tr --run runs/nn-106-tr --out runs/teacher4s > runs/teacher4s.log 2>&1
for r in nn-104 nn-105 nn-106; do echo "$r $(grep -o '"val": [0-9.]*' runs/$r-tr/run.json | head -1)"; done
ls runs/teacher4s | head -3; ls runs/teacher4s | wc -l
echo TEACHER4S_DONE
