#!/usr/bin/env bash
# Build every feature set on a freshly set up box (after setup_remote.sh), in parallel:
# v2 (avito.features) for val, test and train chunks 0-3 (GBDT), c1 (build_collab), c2 (build_window).
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/remote_env.sh
mkdir -p runs
export AVITO_THREADS=10 POLARS_MAX_THREADS=10 NUMBA_NUM_THREADS=10
.venv/bin/python -I -c "
from avito.features import features_file
for s in ('val', 'test', 'train_000_063', 'train_064_127', 'train_128_191', 'train_192_255'):
    print(features_file(f'data/compact/{s}'), flush=True)
" > runs/build_v2.log 2>&1 &
.venv/bin/python -I scripts/build_collab.py > runs/build_collab.log 2>&1 &
.venv/bin/python -I scripts/build_window.py > runs/build_window.log 2>&1 &
wait
echo BUILD_ALL_DONE
