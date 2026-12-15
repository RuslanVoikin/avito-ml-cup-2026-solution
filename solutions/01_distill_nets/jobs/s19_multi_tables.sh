#!/bin/bash
# Multi-vector tables (item2vec 64 + audience 128 = 192-d) for the gen-15 multi-vector student (2026-11-12).
# CPU-only, nice'd, one process per split in parallel (box: 255 cores, 1 TB RAM); gen-15 waits for MULTI_TABLES_DONE.
cd /workspace/avito || exit 1
mkdir -p runs/multi_tables runs/multi_tables_logs
pids=()
for s in data/compact/val data/compact/test data/compact/train_*_*; do
  nice -n 19 .venv/bin/python -I scripts/build_multi_tables.py runs/multi_tables runs/i2v_model,runs/aud_model "$s" \
    > "runs/multi_tables_logs/$(basename "$s").log" 2>&1 &
  pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
n=$(ls runs/multi_tables/*_i2v.npz 2>/dev/null | wc -l)
if [ "$fail" = 0 ] && [ "$n" = 10 ]; then
  echo "MULTI_TABLES_DONE" >> runs/s19_markers.log
else
  echo "MULTI_TABLES_FAILED fail=$fail n=$n" >> runs/s19_markers.log
fi
