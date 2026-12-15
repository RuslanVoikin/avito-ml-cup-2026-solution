# Session 19 add-on (2026-11-11): AUDIENCE VECTORS gate. scripts/build_audience.py = each item's mean unit user embedding over
# the users whose history holds it (128-d, the user-tower space; val cosine to the current user: AUC 0.589 on covered
# candidates with tiny local audiences). Built on the CPU while gen-11 trains; gate after gen-11 on both GPUs:
#   ac-c2 / ac-c3: small recipe (3 ep, hist-layers 1), teacher-11, seeds 2 / 3, no vectors  (fresh controls: teacher-11)
#   ac-t2 / ac-t3: same + --i2v-dir runs/aud_tables (128-d audience vectors through the i2v path)
# PRE-REGISTERED: adopt for the next generation if ac-t{2,3} - ac-c{2,3} > 0 on both seeds and the mean >= +0.0005.
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SPL_ALL="$(for d in data/compact/train_*_*; do printf -- "--split %s " "$d"; done) --split data/compact/val --split data/compact/test"
TABLE_SPLITS="$(ls -d data/compact/train_*_*) data/compact/val data/compact/test"
until grep -q "^I2V_READY" runs/s19_markers.log 2>/dev/null; do sleep 60; done
[ -f runs/aud_model/vectors.npy ] || nice -n 15 .venv/bin/python -I scripts/build_audience.py $SPL_ALL --out runs/aud_model > runs/aud_model.log 2>&1
[ -f runs/aud_tables/test_i2v.npz ] || nice -n 15 .venv/bin/python -I scripts/build_i2v_tables.py runs/aud_model runs/aud_tables $TABLE_SPLITS > runs/aud_tables.log 2>&1
echo AUD_READY >> runs/s19_markers.log
until grep -q "^GEN11_DONE" runs/s19_markers.log 2>/dev/null; do sleep 60; done; sleep 60
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
C="--epochs 3 --eval-every 8000 --hist-layers 1 --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --ema 0.999 --amp fp16 --fast --distill runs/teacher11 --distill-form softmax --distill-weight 2.0 --end-bias --snap-evals 4"
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $C --seed 2 --out runs/ac-c2 > runs/ac-c2.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $C --seed 2 --i2v-dir runs/aud_tables --out runs/ac-t2 > runs/ac-t2.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/train_nn.py $ALL $C --seed 3 --out runs/ac-c3 > runs/ac-c3.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/train_nn.py $ALL $C --seed 3 --i2v-dir runs/aud_tables --out runs/ac-t3 > runs/ac-t3.log 2>&1 &
wait
.venv/bin/python - <<'PY'
import json
for s in (2, 3):
    try:
        c = json.load(open(f"runs/ac-c{s}/run.json")); t = json.load(open(f"runs/ac-t{s}/run.json"))
        print(f"seed {s}: control {c['snap_val']:.5f} (b {c['snap_val_b']:.5f}) | audience {t['snap_val']:.5f} (b {t['snap_val_b']:.5f}) | diff {t['snap_val'] - c['snap_val']:+.5f} (b {t['snap_val_b'] - c['snap_val_b']:+.5f})")
    except Exception as e:
        print("seed", s, "missing", e)
PY
echo AUDGATE_DONE >> runs/s19_markers.log
