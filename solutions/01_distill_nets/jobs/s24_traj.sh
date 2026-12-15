#!/bin/bash
# s24_ wrapper (2026-11-18): f5 trajectory screen on the ruler (CPU, nice 19). Markers TRAJ.
cd /workspace/avito || exit 1
echo "TRAJ $(date -u +%H:%M) start" >> runs/s19_markers.log
nice -n 19 env OMP_NUM_THREADS=4 .venv/bin/python -I /workspace/agents/main/ruler_f5traj_1118.py > /workspace/agents/main/ruler_f5traj_1118.txt 2>&1
echo "TRAJ $(date -u +%H:%M) exit $?" >> runs/s19_markers.log
echo "TRAJ DONE" >> runs/s19_markers.log
