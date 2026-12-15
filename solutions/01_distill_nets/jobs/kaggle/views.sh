# Kaggle CPU kernel avito-views: past popularity of val / test candidates among other users (history events with the
# same item; scripts/build_item_views.py) with the FULL train as the reference (val) and train + val (test).
set -euxo pipefail
REF=$(for d in data/compact/train_*_*; do printf -- "--reference %s " "$d"; done)
python scripts/build_item_views.py $REF --features-dir /kaggle/working/features
ls -la /kaggle/working/features
