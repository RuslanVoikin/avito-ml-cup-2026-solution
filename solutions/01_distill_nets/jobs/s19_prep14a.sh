# Session 19, gen-14 preparation that costs no extra box time (2026-11-12 ~05:20 UTC): when nn-173 / nn-176 end
# (GEN13_DONE), rescore them on the train chunks in their freed GPU slots while nn-177 / nn-178 still train.
# gen-14 itself (jobs/s19_gen14.sh) starts only after a separate decision + a vast top-up.
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "^GEN13_DONE" runs/s19_markers.log 2>/dev/null; do sleep 60; done; sleep 60
SPLITS=$(for d in data/compact/train_*_*; do printf -- "--score-split %s " "$d"; done)
lane() { gpu=$1; shift; for r in "$@"; do [ -f runs/$r-tr/run.json ] || CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -I scripts/rescore_nn.py --run runs/$r --skip-test $SPLITS --out runs/$r-tr > runs/$r-tr.log 2>&1; echo "RESCORED $r"; done; }
lane 1 nn-173 &
lane 0 nn-176 &
wait
echo PREP14A_DONE >> runs/s19_markers.log
