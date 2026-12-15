# Session 19: item2vec rebuild (gensim was missing at boot; the s19_gen11 subshell failed). Marker only on success.
set -x
source scripts/remote_env.sh
SPL_ALL="$(for d in data/compact/train_*_*; do printf -- "--split %s " "$d"; done) --split data/compact/val --split data/compact/test"
TABLE_SPLITS="$(ls -d data/compact/train_*_*) data/compact/val data/compact/test"
rm -rf runs/i2v_model runs/i2v_tables
nice -n 10 .venv/bin/python -I scripts/build_item2vec.py $SPL_ALL --workers 40 --out runs/i2v_model > runs/i2v_model.log 2>&1 \
  && nice -n 10 .venv/bin/python -I scripts/build_i2v_tables.py runs/i2v_model runs/i2v_tables $TABLE_SPLITS > runs/i2v_tables.log 2>&1 \
  && echo I2V_READY >> runs/s19_markers.log
echo I2VBUILD_END
