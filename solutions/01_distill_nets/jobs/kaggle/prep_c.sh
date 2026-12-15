# Kaggle CPU kernel avito-prep-c: compact train parts 384-511 (~11 GB).
set -euxo pipefail
python scripts/prepare.py --data data/competition --out /kaggle/working/compact \
    --split train:384-447 --split train:448-511
du -sh /kaggle/working/compact/*
