# Kaggle CPU kernel avito-gbdt-knrm: do kernel-pooling features help a GBDT, which cannot build a similarity
# histogram over the history by itself? LightGBM lambdarank on half of train chunk 0 (v2 features) without / with
# the K-NRM features (scripts/build_knrm.py on CPU). Outputs both run dirs (val / test scores).
set -euxo pipefail
export AVITO_THREADS=4 POLARS_MAX_THREADS=4 NUMBA_NUM_THREADS=4 OMP_NUM_THREADS=4
python - <<'PY'
from avito.features import features_file
for s in ("val", "test", "train_000_063"):
    print(features_file(f"data/compact/{s}"), flush=True)
PY
python scripts/build_knrm.py --device cpu --split data/compact/val --split data/compact/test --split data/compact/train_000_063
mkdir -p /kaggle/working/runs
python scripts/train_lgb.py --train data/compact/train_000_063 --train-frac 0.5 --out /kaggle/working/runs/lgb-c0h-v2
python scripts/train_lgb.py --train data/compact/train_000_063 --train-frac 0.5 --extra knrm --out /kaggle/working/runs/lgb-c0h-knrm
