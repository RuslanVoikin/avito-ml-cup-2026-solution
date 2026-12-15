# Kaggle CPU kernel avito-covis: item-item co-visitation of val / test candidates with the user's last 20 history items
# in earlier histories (scripts/build_covis.py), full train as the source (+ val histories for test).
set -euxo pipefail
REF=$(for d in data/compact/train_*_*; do printf -- "--reference %s " "$d"; done)
python scripts/build_covis.py $REF --features-dir /kaggle/working/features
ls -la /kaggle/working/features
