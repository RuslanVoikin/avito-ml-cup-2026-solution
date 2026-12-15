# Session 19 (2026-11-11, old box NL 2x4090, $1.018/h): GENERATION 11 = honest-snapshot teacher + ID vectors.
# Base: the snapshot-only new generation (nn-159/161/162/163/164) instead of the val-selected ssl7 set.
#   teacher-11 = z-avg of nn-157, nn-158, nn-159, nn-162, nn-163 (honest-snapshot d192 / d256 students; nn-161 d128 left out:
#                dropping it helps the snapshot blend on val; nn-164 cannot be rescored — its item2vec vectors were lost)
#   item2vec (full corpus, as nn-164)  -> nn-165 (seed 401), nn-166 (seed 402) on GPU 1
#   GPSD ID vectors (scripts/pretrain_ids.py, warm start from item2vec) -> nn-167 (seed 401), nn-168 (seed 402) on GPU 0
#   all: d192 4+3, decoupled fp16 SSL, item tower 4x / 3, cross-head 2, --end-bias, KD w 2 (teacher-11), 12 ep, snap-evals 6,
#   vector tables in host RAM (nn.py I2V_ON_HOST) so two students fit on one GPU.
# Pairs: 165 vs 167 and 166 vs 168 = GPSD vs skip-gram vectors at full scale (same seeds).
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "^BOOT_EXIT=0" runs/build_all.log 2>/dev/null; do sleep 30; done
SPL_ALL="$(for d in data/compact/train_*_*; do printf -- "--split %s " "$d"; done) --split data/compact/val --split data/compact/test"
TABLE_SPLITS="$(ls -d data/compact/train_*_*) data/compact/val data/compact/test"
# CPU: item2vec (same recipe as the 11-10 vectors) -> tables
( nice -n 10 .venv/bin/python -I scripts/build_item2vec.py $SPL_ALL --workers 40 --out runs/i2v_model > runs/i2v_model.log 2>&1
  nice -n 10 .venv/bin/python -I scripts/build_i2v_tables.py runs/i2v_model runs/i2v_tables $TABLE_SPLITS > runs/i2v_tables.log 2>&1
  echo I2V_READY >> runs/s19_markers.log ) &
# GPUs: rescore the train chunks with the teacher members, then teacher-11
until [ -f runs/UPLOAD_DONE ]; do sleep 30; done
SPLITS=$(for d in data/compact/train_*_*; do printf -- "--score-split %s " "$d"; done)
lane() { gpu=$1; shift; for r in "$@"; do CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -I scripts/rescore_nn.py --run runs/$r --skip-test $SPLITS --out runs/$r-tr > runs/$r-tr.log 2>&1; echo "RESCORED $r $(grep -o '"val": [0-9.]*' runs/$r-tr/run.json | head -1)"; done; }
lane 0 nn-157 nn-159 &
lane 0 nn-158 &
lane 1 nn-162 &
lane 1 nn-163 &
for r in nn-157 nn-158 nn-159 nn-162 nn-163; do until [ -f runs/$r-tr/run.json ]; do sleep 30; done; done
CHUNKS=$(for d in data/compact/train_*_*; do printf -- "--split %s " "$d"; done)
RUNS=$(for r in nn-157 nn-158 nn-159 nn-162 nn-163; do printf -- "--run runs/%s-tr " "$r"; done)
.venv/bin/python -I scripts/make_teacher.py $CHUNKS $RUNS --out runs/teacher11 > runs/teacher11.log 2>&1
echo TEACHER11_DONE >> runs/s19_markers.log
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
K="--amp fp16 --ema 0.999 --distill runs/teacher11 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 12 --fast --end-bias --snap-evals 6"
ARCH="--cross-layers 4 --hist-layers 3 --d 192 --fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --hist-mask 0.15 --mask-aux 1.0"
# GPU 1: skip-gram students as soon as the item2vec tables exist
( until grep -q "^I2V_READY" runs/s19_markers.log 2>/dev/null; do sleep 60; done
  CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/train_nn.py $ALL $K $ARCH --i2v-dir runs/i2v_tables --seed 401 --out runs/nn-165 > runs/nn-165.log 2>&1 &
  sleep 180
  CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/train_nn.py $ALL $K $ARCH --i2v-dir runs/i2v_tables --seed 402 --out runs/nn-166 > runs/nn-166.log 2>&1 &
  wait ) &
# GPU 0: GPSD vectors (warm start from item2vec) -> tables -> GPSD students
( until grep -q '"vocabulary"' runs/i2v_model.log 2>/dev/null; do sleep 60; done   # vectors.npy written (warm start)
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/pretrain_ids.py $SPL_ALL --out runs/gpsd_model_full --init runs/i2v_model \
      --epochs 2 --batch 256 --negatives 4096 > runs/gpsd_full.log 2>&1
  nice -n 10 .venv/bin/python -I scripts/build_i2v_tables.py runs/gpsd_model_full runs/gpsd_tables_full $TABLE_SPLITS > runs/gpsd_tables.log 2>&1
  echo GPSD_READY >> runs/s19_markers.log
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $K $ARCH --i2v-dir runs/gpsd_tables_full --seed 401 --out runs/nn-167 > runs/nn-167.log 2>&1 &
  sleep 180
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $K $ARCH --i2v-dir runs/gpsd_tables_full --seed 402 --out runs/nn-168 > runs/nn-168.log 2>&1 &
  wait ) &
wait
echo GEN11_DONE >> runs/s19_markers.log
