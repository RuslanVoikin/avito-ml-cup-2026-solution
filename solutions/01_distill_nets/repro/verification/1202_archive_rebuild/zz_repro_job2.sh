#!/bin/bash
# Second wave (02.12): inputs of the members / teachers rebuilt from STORED upstream inputs, each step isolated; compare.
set -u
Z=/workspace/zz_repro
log() { echo "Z2 $(date -u +%H:%M:%S) $*" >> $Z/log.txt; }
until grep -q "ZZ DONE" $Z/log.txt 2>/dev/null; do sleep 30; done
cd /workspace/avito
PY=".venv/bin/python -I"
TR=$(ls -d data/compact/train_*_* | tr '\n' ' ')
cmpdir() {  # cmpdir <new dir> <stored dir> <label>
  local n=0 d=0 miss=""; for f in $2/*; do b=$(basename $f); [ -f $1/$b ] || { miss="$miss $b"; continue; }; n=$((n+1)); cmp -s $1/$b $f || { d=$((d+1)); echo "$3 differs: $b" >> $Z/job2_diff.txt; }; done
  log "$3: $n files compared, $d differ; not rebuilt:${miss:- none}"; }
log "start; free $(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9) GB"
( nice -n 10 env OMP_NUM_THREADS=4 $PY $Z/code2/r15_randomized_feeds.py --out $Z/randp --train $TR --xfeat --sample 100000 > $Z/j2_randp.log 2>&1; log "randp rc $?"; cmpdir $Z/randp runs/randp RANDP ) &
( nice -n 10 env OMP_NUM_THREADS=4 $PY scripts/build_f5dyn.py --out $Z/xfeat_f5r --train $TR --randp runs/randp --horizon --hist-later --seed 0 > $Z/j2_f5r.log 2>&1; log "xfeat_f5r rc $?"; cmpdir $Z/xfeat_f5r /workspace/avito/xfeat_f5r XFEAT_F5R ) &
( nice -n 10 env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 $PY $Z/code2/build_xfeat_next.py > $Z/j2_f5n.log 2>&1; log "xfeat_f5n rc $?"; cmpdir $Z/xfeat_f5n /workspace/avito/xfeat_f5n XFEAT_F5N ) &
( nice -n 10 env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 $PY $Z/code2/build_teacher_t15n.py > $Z/j2_t15n.log 2>&1; log "teacherT15n rc $?"; cmpdir $Z/teacherT15n runs/teacherT15n TEACHER_T15N
  nice -n 10 env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 $PY $Z/code2/build_teacher_t15n_cf.py > $Z/j2_t15ncf.log 2>&1; log "teacherT15n_cf rc $?"; cmpdir $Z/teacherT15n_cf runs/teacherT15n_cf TEACHER_T15N_CF ) &
wait
log "ALL PARTS FINISHED"
echo "Z2 DONE" >> $Z/log.txt
