# Session 8 (CPU, next to the GPU jobs): out-of-fold GBDT logits on every train chunk for a GBDT-informed distillation
# teacher (the GBDT is the most diverse family: corr 0.82 with today's NN students, still +0.0004 in the blend).
# v2 features for val + the 8 train chunks (2 processes at a time, 6 threads, nice), GBDT-B = r1-c0-c1's recipe
# trained on chunk 1, then r1-c0-c1 (trained on chunk 0) scores chunks 1-7 and GBDT-B scores chunk 0 -> runs/gbdt-oof.
set -x
source scripts/remote_env.sh
export AVITO_THREADS=6 POLARS_MAX_THREADS=6 NUMBA_NUM_THREADS=6 OMP_NUM_THREADS=6
build() { nice -n 10 .venv/bin/python -I -c "from avito.features import features_file; print(features_file('data/compact/$1'), flush=True)" >> runs/build_v2.log 2>&1; }
for pair in "val train_064_127" "train_000_063 train_128_191" "train_192_255 train_256_319" "train_320_383 train_384_447" "train_448_511 test"; do
    for s in $pair; do build $s & done
    wait
done
echo V2_DONE
nice -n 10 .venv/bin/python -I scripts/train_lgb.py --train data/compact/train_064_127 --extra c1 --param num_threads=12 --out runs/r1-c1-c1 > runs/r1-c1-c1.log 2>&1
echo GBDTB_DONE
nice -n 10 .venv/bin/python -I scripts/predict_lgb.py --run runs/r1-c0-c1 $(for d in data/compact/train_*_*; do [ "$(basename $d)" = train_000_063 ] || printf -- "--split %s " "$d"; done) --out runs/gbdt-oof > runs/gbdt-oof.log 2>&1
nice -n 10 .venv/bin/python -I scripts/predict_lgb.py --run runs/r1-c1-c1 --split data/compact/train_000_063 --out runs/gbdt-oof >> runs/gbdt-oof.log 2>&1
echo GBDT_OOF_DONE
