# Kaggle CPU kernel avito-ucat: the user's own past contacts / exposures by category from train labels
# (scripts/build_user_cat.py) for val and test candidates, full train as the reference.
set -euxo pipefail
REF=$(for d in data/compact/train_*_*; do printf -- "--reference %s " "$d"; done)
python scripts/build_user_cat.py $REF --features-dir /kaggle/working/features
ls -la /kaggle/working/features
