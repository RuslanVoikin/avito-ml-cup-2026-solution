# Kaggle CPU kernel avito-prep-b: compact train parts 192-383 (~16.6 GB).
set -euxo pipefail
python scripts/prepare.py --data data/competition --out /kaggle/working/compact \
    --split train:192-255 --split train:256-319 --split train:320-383
du -sh /kaggle/working/compact/*
