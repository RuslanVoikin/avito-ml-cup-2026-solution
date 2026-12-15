#!/bin/bash
# Night prep v2 for the gen-16 family (2026-11-13: deleting the 42 GB list and the
# old multi tables): ONLY if the multi-vector replication holds (honest snapshot nn-192 − nn-193 >= +0.0005):
#   1. free ~42 GB of dead or rebuildable files (list below);
#   2. build the leak-free audience model (build_audience.py --drop-shown, min count 5) -> runs/aud5_clean_model;
#   3. after nn-194 (the last run reading runs/multi_tables) is done: delete the leaky runs/multi_tables (58 GB; new students
#      use the clean one, and old multi students must be rescored on clean tables for any teacher anyway, round 18);
#   4. build runs/multi_clean_tables = item2vec 64 + clean audience 128, the same 192-d layout as runs/multi_tables, one
#      table per split (a single gather per batch: as fast as nn-184).
# Otherwise nothing is deleted. Named jobs/s19_* so that night_finalize.sh waits for it.
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export OMP_NUM_THREADS=2
LIMIT=$(date -d "2026-11-14 03:00 UTC" +%s)
snap() { python3 -c "import json,sys; v=json.load(open('runs/$1/run.json')).get('snap_val'); print(v if v else '')" 2>/dev/null; }
echo "NIGHTPREP v2 armed (waits for nn-192 / nn-193)" >> runs/s19_markers.log
until { [ -n "$(snap nn-192)" ] && [ -n "$(snap nn-193)" ]; } || [ "$(date +%s)" -ge "$LIMIT" ]; do sleep 120; done
a=$(snap nn-192); b=$(snap nn-193)
if [ -z "$a" ] || [ -z "$b" ]; then echo "NIGHTPREP skipped: nn-192 / nn-193 not finished by the limit" >> runs/s19_markers.log; exit 0; fi
go=$(python3 -c "print(1 if $a - $b >= 0.0005 else 0)")
diff=$(python3 -c "print('%+.5f' % ($a - $b))")
if [ "$go" != 1 ]; then echo "NIGHTPREP skipped: nn-192 − nn-193 = $diff < +0.0005 (nothing deleted)" >> runs/s19_markers.log; exit 0; fi
echo "NIGHTPREP go: nn-192 − nn-193 = $diff; freeing space" >> runs/s19_markers.log
free() { df -BG --output=avail /workspace | tail -1 | tr -dc '0-9'; }
before=$(free)
for p in runs/gpsd2_tables_full runs/gpsd2_model_full/table_raw.npy runs/gpsd_model_full runs/xfeat_uprev runs/i2v_eng \
         runs/teacher11 runs/teacher12 runs/teacher13 runs/teacher13m runs/aud_small_model; do
  if [ -e "$p" ]; then rm -rf -- "$p" && echo "  deleted $p" >> runs/s19_nightprep.log; fi
done
echo "NIGHTPREP freed: ${before} GB -> $(free) GB free" >> runs/s19_markers.log
SPLITS=$(ls -d data/compact/train_*_* | tr '\n' ' ')" data/compact/val data/compact/test"
ARGS=$(for d in $SPLITS; do printf -- "--split %s " "$d"; done)
[ -f runs/aud5_clean_model/vectors.npy ] || nice -n 10 .venv/bin/python -I scripts/build_audience.py $ARGS --out runs/aud5_clean_model --drop-shown > runs/aud5_clean_model.log 2>&1
if [ ! -f runs/aud5_clean_model/vectors.npy ]; then echo "NIGHTPREP FAILED: clean audience model not built" >> runs/s19_markers.log; exit 1; fi
echo "NIGHTPREP clean audience model built ($(free) GB free); waiting for nn-194" >> runs/s19_markers.log
until [ -n "$(snap nn-194)" ] || [ "$(date +%s)" -ge "$LIMIT" ]; do sleep 120; done
if [ -z "$(snap nn-194)" ]; then echo "NIGHTPREP stopped before deleting runs/multi_tables: nn-194 not finished by the limit" >> runs/s19_markers.log; exit 0; fi
if pgrep -f "[i]2v-dir runs/multi_tables" > /dev/null; then echo "NIGHTPREP stopped: a process still reads runs/multi_tables" >> runs/s19_markers.log; exit 0; fi
rm -rf -- runs/multi_tables && echo "  deleted runs/multi_tables" >> runs/s19_nightprep.log
echo "NIGHTPREP old multi tables deleted ($(free) GB free); building runs/multi_clean_tables" >> runs/s19_markers.log
mkdir -p runs/multi_clean_tables runs/multi_clean_logs
for d in $SPLITS; do
  nice -n 10 .venv/bin/python -I scripts/build_multi_tables.py runs/multi_clean_tables runs/i2v_model,runs/aud5_clean_model "$d" > "runs/multi_clean_logs/$(basename "$d").log" 2>&1 &
done
wait
n=$(ls runs/multi_clean_tables/*_i2v.npz 2>/dev/null | wc -l)
echo "NIGHTPREP_DONE multi_clean_tables=$n $(grep -h '^val' runs/multi_clean_logs/val.log | head -1) ($(free) GB free)" >> runs/s19_markers.log
