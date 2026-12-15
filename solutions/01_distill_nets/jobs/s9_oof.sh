# Session 9: cross-fitted teacher once both half-teachers have scored the other half:
#   runs/teacher-oof = z(nn-tb's logits) on chunks 0-3 + z(nn-ta's logits) on chunks 4-7 (no point is scored by a teacher that saw it)
#   runs/teacher-mix = z-average of teacher-2 and teacher-oof
set -x
source scripts/remote_env.sh
until grep -q "^TAOOF_DONE" runs/s9_gpu0-job.log 2>/dev/null && grep -q "^TBOOF_DONE" runs/s9_gpu1-job.log 2>/dev/null; do sleep 30; done
.venv/bin/python -I scripts/make_teacher.py --split data/compact/train_000_063 --split data/compact/train_064_127 --split data/compact/train_128_191 --split data/compact/train_192_255 --run runs/nn-tb-oof --out runs/teacher-oof
.venv/bin/python -I scripts/make_teacher.py --split data/compact/train_256_319 --split data/compact/train_320_383 --split data/compact/train_384_447 --split data/compact/train_448_511 --run runs/nn-ta-oof --out runs/teacher-oof
CHUNKS=$(for d in data/compact/train_*_*; do printf -- "--split %s " "$d"; done)
.venv/bin/python -I scripts/make_teacher.py $CHUNKS --run runs/teacher2 --run runs/teacher-oof --out runs/teacher-mix
ls -la runs/teacher-oof runs/teacher-mix
echo TEACHER_OOF_DONE
