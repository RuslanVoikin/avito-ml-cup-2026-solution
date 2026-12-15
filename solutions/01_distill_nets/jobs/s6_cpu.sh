# Session 6, CPU side (the GPU trains nn-30 / nn-31): do kernel-pooling features help a GBDT, which cannot build a
# similarity histogram over the history by itself? LightGBM on train chunk 0 with the v2 features, without and with
# the K-NRM features (scripts/build_knrm.py on CPU). 10 of the 15 CPU threads.
set -x
mkdir -p runs
source scripts/remote_env.sh
export AVITO_THREADS=10 POLARS_MAX_THREADS=10 NUMBA_NUM_THREADS=10 OMP_NUM_THREADS=10
until grep -q "^BOOT_EXIT=" runs/build_all.log 2>/dev/null; do sleep 30; done
grep -q "^BOOT_EXIT=0" runs/build_all.log || exit 1
.venv/bin/python -I -c "
from avito.features import features_file
for s in ('val', 'test', 'train_000_063'):
    print(features_file(f'data/compact/{s}'), flush=True)
" > runs/s6_v2.log 2>&1
.venv/bin/python -I scripts/build_knrm.py --device cpu --split data/compact/val --split data/compact/test --split data/compact/train_000_063 > runs/s6_knrm.log 2>&1
.venv/bin/python -I scripts/train_lgb.py --train data/compact/train_000_063 --out runs/lgb-c0-v2 > runs/lgb-c0-v2.log 2>&1
.venv/bin/python -I scripts/train_lgb.py --train data/compact/train_000_063 --extra knrm --out runs/lgb-c0-knrm > runs/lgb-c0-knrm.log 2>&1
echo S6CPU_DONE
