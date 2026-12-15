# Session 19 candidate (prepared 2026-11-10 evening, run only if the item2vec gates pass): GPSD-style behavioural ID
# vectors (scripts/pretrain_ids.py: causal next-item transformer, sampled softmax over 4096 uniform negatives, row-wise
# Adagrad ID table, warm start from the skip-gram vectors) -> per-split tables -> gate against the skip-gram tables.
#   CORPUS=full (train + val + test histories, as runs/i2v_model) or past (train only, as runs/i2v_model_past)
# Gate: iv-g2 / iv-g3, same small recipe / teacher-10 / seeds as hg-c2 / hg-c3 (controls) and iv-t2 / iv-t3 (skip-gram).
# PRE-REGISTERED: replace the skip-gram vectors if iv-g{2,3} - iv-t{2,3} > 0 on both seeds and the mean >= +0.0003.
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CORPUS=${CORPUS:-full}
if [ "$CORPUS" = past ]; then INIT=runs/i2v_model_past; SPL=$(for d in data/compact/train_*_*; do printf -- "--split %s " "$d"; done)
else INIT=runs/i2v_model; SPL="$(for d in data/compact/train_*_*; do printf -- "--split %s " "$d"; done) --split data/compact/val --split data/compact/test"; fi
OUT=runs/gpsd_model_$CORPUS
[ -f $OUT/vectors.npy ] || CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/pretrain_ids.py $SPL --out $OUT --init $INIT \
    --epochs 2 --batch 256 --negatives 4096 > runs/gpsd_$CORPUS.log 2>&1
sed -e "s#runs/i2v_model#$OUT#g" -e "s#runs/i2v_tables#runs/gpsd_tables_$CORPUS#g" runs/build_i2v_tables.py > runs/build_gpsd_tables.py
[ -f runs/gpsd_tables_$CORPUS/test_i2v.npz ] || nice -n 19 .venv/bin/python -I runs/build_gpsd_tables.py > runs/gpsd_tables_$CORPUS.log 2>&1
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
C="--epochs 3 --eval-every 8000 --hist-layers 1 --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --ema 0.999 --amp fp16 --fast --distill runs/teacher10 --distill-form softmax --distill-weight 2.0 --end-bias --snap-evals 4"
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $C --seed 2 --i2v-dir runs/gpsd_tables_$CORPUS --out runs/iv-g2 > runs/iv-g2.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/train_nn.py $ALL $C --seed 3 --i2v-dir runs/gpsd_tables_$CORPUS --out runs/iv-g3 > runs/iv-g3.log 2>&1 &
wait
.venv/bin/python - <<'PY'
import json
def snap(r):
    try: return json.load(open(f"runs/{r}/run.json"))["snap_val"]
    except Exception: return None
for s in (2, 3):
    c, t, g = snap(f"hg-c{s}"), snap(f"iv-t{s}"), snap(f"iv-g{s}")
    print(f"seed {s}: control {c} | skip-gram {t} | gpsd {g} | gpsd - skip-gram {None if None in (t, g) else round(g - t, 5)} | gpsd - control {None if None in (c, g) else round(g - c, 5)}")
PY
echo GPSD_DONE
