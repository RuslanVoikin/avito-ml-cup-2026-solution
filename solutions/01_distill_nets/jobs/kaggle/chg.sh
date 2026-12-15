# Kaggle CPU kernel avito-chg: listing-change features (scripts/build_item_change.py) with the FULL train as the
# earlier snapshot (val) and train + val (test). On val with train16 only: +0.0009 [+0.0001, +0.0018] over blend-09.
set -euxo pipefail
REF=$(for d in data/compact/train_*_*; do printf -- "--reference %s " "$d"; done)
python scripts/build_item_change.py $REF --features-dir /kaggle/working/features
ls -la /kaggle/working/features
