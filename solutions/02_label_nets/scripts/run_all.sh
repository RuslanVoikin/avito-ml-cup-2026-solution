#!/bin/bash
# The whole solution from the raw data: caches -> teacher -> students -> fold models -> blend.
#   bash scripts/run_all.sh            # everything from scratch, the teacher too (~75 h on one 16 GB GPU)
#   TEACHER=weights bash scripts/run_all.sh   # the teacher from the shipped weights of its 8 seeds (~19 h less)
# Every step skips the models that are already finished, so the script can be restarted after an interruption.
D="$(dirname "$0")"
[ "${TEACHER:-train}" = train ] || [ -d "$D/../weights-teacher" ] || { echo "missing: weights-teacher/ (the weights are not part of this code repository, see README.md)"; exit 1; }
bash "$D/01_caches.sh" && bash "$D/02_teacher.sh" "${TEACHER:-train}" && bash "$D/03_students.sh" && bash "$D/04_folds.sh" && bash "$D/05_blend.sh"
