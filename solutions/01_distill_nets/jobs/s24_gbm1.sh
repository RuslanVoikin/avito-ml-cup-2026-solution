#!/bin/bash
# GBM1 (2026-11-19 ~03:30 MSK; CPU only, nice 19, next to s36): LightGBM lambdarank member on the fit half of the randomized
# train feeds (runs/agents/main/gbdt_member_1119.py -> /workspace/agents/main/gbdt_member/{gb1, gb1-ho}). Prefix s24_ keeps the box up.
#   copy as jobs/s24_gbm1.sh;  setsid -f nohup bash jobs/s24_gbm1.sh > runs/s24_gbm1.out 2>&1 < /dev/null
cd /workspace/avito || exit 1
nice -n 19 env OMP_NUM_THREADS=4 .venv/bin/python -I /workspace/agents/main/gbdt_member_1119.py > runs/gbm1.log 2>&1 \
  || { echo "GBM1 $(date -u +%H:%M) FAILED ($(tail -2 runs/gbm1.log | tr '\n' ' ' | cut -c1-200))" >> runs/s19_markers.log; echo "GBM1 DONE" >> runs/s19_markers.log; }
