#!/bin/bash
# Step 3 (GPU): 4 hard-label teachers (seeds 951, 952; without / with our f5 columns) -> their scores on train -> 2 averaged teachers.
# Two cards: "GPU=0 bash scripts/03_teachers.sh train hz_t951 hz_t952" and "GPU=1 ... train hz_t951f hz_t952f", then without arguments.
source "$(dirname "$0")/common.sh"; source "$(dirname "$0")/train_member.sh"
if [ "${1:-}" = train ]; then shift; for m in "$@"; do train_member "$m"; done; exit 0; fi
for m in $TEACHERS_A $TEACHERS_F; do train_member "$m"; done
TD="$HZ/artifacts/teachers"; CK="$HZ/artifacts/runs/checkpoints"
dump() {  # dump FILE MEMBER...: the summed train scores of the teachers
  local f=$1 c=(); shift; for m in "$@"; do c+=("$CK/$m.pt"); done
  mkdir -p "$TD"; rm -f "${TD:?}/${f:?}.npy" "${TD:?}/${f:?}.n"
  on_gpu "$PYH" -I "$PYD/run_low_memory.py" $(host_table_flag) scripts/05_build_teacher.py dump "${c[@]}" --out-file "$TD/$f.npy" --device cuda:0; }
average() { rm -f "${TD:?}/${1:?}.npy"; (cd "$HZ" && "$PYH" scripts/05_build_teacher.py average "configs/recipes/$1.toml"); }
step dump_teacher_hzA dump teacher_hzA $TEACHERS_A
step dump_teacher_hzF dump teacher_hzF $TEACHERS_F
step teacher_hz_asis average teacher_hz_asis
step teacher_hz_f5n average teacher_hz_f5n
