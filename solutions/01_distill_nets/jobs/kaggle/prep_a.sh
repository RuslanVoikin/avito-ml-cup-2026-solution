# Kaggle CPU kernel avito-prep-a: compact val, test and train parts 0-191 (~17.6 GB of the ~20 GB output limit).
set -euxo pipefail
python scripts/prepare.py --data data/competition --out /kaggle/working/compact \
    --split val --split test --split train:0-63 --split train:64-127 --split train:128-191
du -sh /kaggle/working/compact/*
