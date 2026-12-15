#!/bin/bash
# w73 (25.11 ~13:30 MSK): a second draw (seed 1) of the test-density f5 pool for the f5-pool
# diversity / augmentation test. Box CPU only, next to training at nice 10.
#   scripts/build_f5dyn.py --randp --horizon --hist-later --seed 1 -> /workspace/avito/xfeat_f5r_s1 (15 columns, as xfeat_f5r with seed 0)
#   build_xfeat_next_seed.py --seed 1 --unlink-src         -> /workspace/avito/xfeat_f5n_s1 (19 columns, as xfeat_f5n)
# Checks: val / test files must equal xfeat_f5n's bit for bit (their features come from the split itself); train files must differ.
cd /workspace/avito || exit 1
source scripts/remote_env.sh
log() { echo "W73 $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
PY=.venv/bin/python; NB=/workspace/agents/main/f5pool/build_xfeat_next_seed.py; X=/workspace/avito
[ "$(md5sum < scripts/build_f5dyn.py | cut -c1-8)" = 19bfeeba ] || { log "STOP: build_f5dyn.py md5"; exit 1; }
{ [ -e $X/xfeat_f5r_s1 ] || [ -e $X/xfeat_f5n_s1 ]; } && { log "STOP: s1 dirs exist"; exit 1; }
free=$(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9); [ "${free:-0}" -ge 13 ] || { log "STOP: only ${free} GB free"; exit 1; }
TR=$(ls -d data/compact/train_*_* | tr '\n' ' ')
log "f5 pool seed 1: build started (pid $$)"; t0=$(date +%s)
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 nice -n 10 $PY -I scripts/build_f5dyn.py --out $X/xfeat_f5r_s1 --train $TR --randp runs/randp --horizon \
    --hist-later --seed 1 > runs/xfeat_f5r_s1.log 2>&1 || { log "STOP: build_f5dyn failed ($(tail -1 runs/xfeat_f5r_s1.log | cut -c1-120))"; exit 1; }
log "15 columns done ($(( ($(date +%s) - t0) / 60 )) min); next-appearance columns"
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 nice -n 10 $PY -I $NB --seed 1 --src $X/xfeat_f5r_s1 --dst $X/xfeat_f5n_s1 --unlink-src > runs/xfeat_f5n_s1.log 2>&1 \
  || { log "STOP: next-appearance columns failed ($(tail -1 runs/xfeat_f5n_s1.log | cut -c1-120))"; exit 1; }
rmdir $X/xfeat_f5r_s1 2>/dev/null
n=$(ls $X/xfeat_f5n_s1/*_x.npy | wc -l)
sv=$(cmp -s $X/xfeat_f5n/val_x.npy $X/xfeat_f5n_s1/val_x.npy && echo yes || echo NO)
st=$(cmp -s $X/xfeat_f5n/test_x.npy $X/xfeat_f5n_s1/test_x.npy && echo yes || echo NO)
tr=$(cmp -s $X/xfeat_f5n/train_000_063_x.npy $X/xfeat_f5n_s1/train_000_063_x.npy && echo SAME || echo differs)
log "xfeat_f5n_s1 done ($(( ($(date +%s) - t0) / 60 )) min): $n files, val identical $sv, test identical $st, train $tr; $(grep -o 'pool [0-9]* rows.*' runs/xfeat_f5n_s1.log | head -1)"
