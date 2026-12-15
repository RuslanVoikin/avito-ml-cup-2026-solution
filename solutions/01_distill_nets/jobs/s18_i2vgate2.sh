# Session 18 gate (2026-11-10): FROZEN BEHAVIOURAL ITEM VECTORS as an NN input (--i2v-dir: item2vec over all histories,
# 64-d, added through a zero-init projection + has-vector flag to every candidate and history token). Treatment runs only:
# the controls are hg-c2 / hg-c3 of jobs/s18_hagegate.sh (same small recipe, teacher-10, seeds, 3 epochs).
# PRE-REGISTERED: adopt if treatment - control > 0 on both seeds by snap_val and the mean >= +0.0005 (b not negative).
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until [ -f runs/i2v_model/vectors.npy ]; do sleep 60; done
[ -f runs/i2v_tables/test_i2v.npz ] || .venv/bin/python -I runs/build_i2v_tables.py > runs/i2v_tables.log 2>&1
# (2026-11-10 18:00 UTC) run now on GPU 0 next to the nn-160 re-run, one treatment at a time (memory)
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
C="--epochs 3 --eval-every 8000 --hist-layers 1 --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --ema 0.999 --amp fp16 --fast --distill runs/teacher10 --distill-form softmax --distill-weight 2.0 --end-bias --snap-evals 4"
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $C --seed 2 --i2v-dir runs/i2v_tables --out runs/iv-t2 > runs/iv-t2.log 2>&1
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $C --seed 3 --i2v-dir runs/i2v_tables --out runs/iv-t3 > runs/iv-t3.log 2>&1
wait
for i in $(seq 1 120); do [ -f runs/hg-c3/run.json ] && grep -q snap_val runs/hg-c3/run.json && break; sleep 60; done
.venv/bin/python - <<'PY'
import json
for s in (2, 3):
    try:
        c = json.load(open(f"runs/hg-c{s}/run.json")); t = json.load(open(f"runs/iv-t{s}/run.json"))
        print(f"seed {s}: control {c['snap_val']:.5f} (b {c['snap_val_b']:.5f}) | item2vec {t['snap_val']:.5f} (b {t['snap_val_b']:.5f}) | diff {t['snap_val'] - c['snap_val']:+.5f} (b {t['snap_val_b'] - c['snap_val_b']:+.5f})")
    except Exception as e:
        print("seed", s, "missing", e)
PY
echo I2VGATE_DONE
