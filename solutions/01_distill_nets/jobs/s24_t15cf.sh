#!/bin/bash
# T15CF (2026-11-19 ~15:15 MSK; box CPU only, nice 19, 16 threads; agreed to proceed with the leak-free teacher):
# builds runs/teacherT15n_cf with /workspace/d15t/build_teacher_t15n_cf.py (K = 5 out-of-fold T15n term on the randomized train rows).
# Runs next to s38 (GPU). Prefix s24_ keeps the box up. Markers "T15CF ...".
#   copy as jobs/s24_t15cf.sh;  setsid -f nohup bash jobs/s24_t15cf.sh > runs/s24_t15cf.out 2>&1 < /dev/null
cd /workspace/avito || exit 1
log() { echo "T15CF $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
log "start (pid $$)"
nice -n 19 env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=16 .venv/bin/python -I /workspace/d15t/build_teacher_t15n_cf.py --k 5 --threads 16 > runs/t15cf.log 2>&1 \
  && log "done ($(grep -o '"+ out-of-fold term": [0-9.]*' runs/teacherT15n_cf/report.json | head -1); $(grep -o '"+ stored term (in-sample)": [0-9.]*' runs/teacherT15n_cf/report.json | head -1))" \
  || log "FAILED ($(tail -2 runs/t15cf.log | tr '\n' ' ' | cut -c1-200))"
echo "T15CF DONE" >> runs/s19_markers.log
