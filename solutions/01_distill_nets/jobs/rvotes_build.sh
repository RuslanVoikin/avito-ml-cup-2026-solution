#!/bin/bash
# rvotes (research_1123 29.11; step 1 of the skip-votes check, REPORT «Дополнение 37–38»).  DRAFT written locally,
# NOT run: CPU-only job for the box that holds the full train.  It builds a teammate's votes of similar users (5 columns) and the same teammate's collabskip
# (2 columns: shown to similar train feeds and not clicked) for VAL and TEST with ALL train feeds as voters.  No GPU, no training code.
#   input : data/compact/train_*_* (8 chunks), data/compact/val, data/compact/test
#   code  : $V/teammate_votes.py + $V/build_teammate_votes.py (copies of runs/agents/research_1123/patches/votes/; md5 checked below)
#   output: runs/rvotes/votes5/{val,test}_x.npy, runs/rvotes/skips2/{val,test}_x.npy (≈ 60 MB together) + runs/rvotes_build.log
# Memory: ≈ 25 GB peak in the main process by the local 1/32 run (1.1 GB there), plus 8 workers' products; the job refuses to start
# with less than 40 GB available and runs at the lowest CPU priority.  Time: minutes for val + test.  Train targets (needed only if the
# columns later become network inputs) are a separate run with --only train.
cd /workspace/avito || exit 1
V=${V:-/workspace/agents/research_1123/votes}; PY=.venv/bin/python; OUT=runs/rvotes
log() { echo "RVOTES $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
exec 9> /tmp/rvotes.lock; flock -n 9 || { echo "another rvotes build is running"; exit 1; }
[ "$(md5sum < $V/teammate_votes.py | cut -c1-8)" = 5adf20bc ] && [ "$(md5sum < $V/build_teammate_votes.py | cut -c1-8)" = 0f7e8749 ] \
  || { log "STOP: votes code md5"; exit 1; }
$PY -I -c "import scipy.sparse, numpy" 2>/dev/null || { log "STOP: scipy / numpy missing in $PY"; exit 1; }
TRAIN=$(ls -d data/compact/train_*_* | tr '\n' ' ')
[ "$(echo $TRAIN | wc -w)" = 8 ] || { log "STOP: expected 8 train chunks, found $(echo $TRAIN | wc -w)"; exit 1; }
AVAIL=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
[ "$AVAIL" -ge 40 ] || { log "STOP: only $AVAIL GB of memory available (need 40)"; exit 1; }
[ -e $OUT/skips2/val_x.npy ] && { log "STOP: $OUT already holds a build"; exit 1; }
log "start (pid $$): votes + skips for val and test, voters = $(echo $TRAIN | wc -w) train chunks, $AVAIL GB available"
nice -n 19 ionice -c 3 $PY -I $V/build_teammate_votes.py --train $TRAIN --val data/compact/val --test data/compact/test \
  --out $OUT --skips --workers 8 --only val,test > runs/rvotes_build.log 2>&1
rc=$?
if [ $rc = 0 ] && [ -s $OUT/skips2/val_x.npy ] && [ -s $OUT/skips2/test_x.npy ] && [ -s $OUT/votes5/val_x.npy ] && [ -s $OUT/votes5/test_x.npy ]; then
  log "done: $(grep -E 'skips2 val|done' runs/rvotes_build.log | tr '\n' ' ' | cut -c1-200); ready for pull (runs/rvotes, runs/rvotes_build.log)"
else
  log "FAILED (exit $rc): $(tail -n 2 runs/rvotes_build.log | tr '\n' ' ' | cut -c1-200)"
fi
