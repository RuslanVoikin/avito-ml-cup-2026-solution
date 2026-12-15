# Session 19 add-on (2026-11-11): CO-ENGAGEMENT item2vec gate — the same skip-gram recipe on histories WITHOUT view events
# (type 1 = 47 % of events): items contacted / saved / called together instead of merely viewed together.
# Built on the CPU after the audience vectors (nice, 16 workers, while gen-11 trains); gate after jobs/s19_audgate.sh:
#   eg-t2 / eg-t3 = small recipe + --i2v-dir runs/i2v_eng_tables vs the fresh teacher-11 controls ac-c2 / ac-c3.
# PRE-REGISTERED: adopt if eg-t{2,3} - ac-c{2,3} > 0 on both seeds and the mean >= +0.0005; vs the all-events vectors
# compare later at full scale.
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SPL_ALL="$(for d in data/compact/train_*_*; do printf -- "--split %s " "$d"; done) --split data/compact/val --split data/compact/test"
TABLE_SPLITS="$(ls -d data/compact/train_*_*) data/compact/val data/compact/test"
until grep -q "^AUD_READY" runs/s19_markers.log 2>/dev/null; do sleep 60; done
[ -f runs/i2v_eng/vectors.npy ] || nice -n 15 .venv/bin/python -I scripts/build_item2vec.py $SPL_ALL --skip-types 1 --workers 16 --out runs/i2v_eng > runs/i2v_eng.log 2>&1
[ -f runs/i2v_eng_tables/test_i2v.npz ] || nice -n 15 .venv/bin/python -I scripts/build_i2v_tables.py runs/i2v_eng runs/i2v_eng_tables $TABLE_SPLITS > runs/i2v_eng_tables.log 2>&1
echo ENG_READY >> runs/s19_markers.log
until grep -q "^AUDGATE_DONE" runs/s19_markers.log 2>/dev/null; do sleep 60; done; sleep 30
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
C="--epochs 3 --eval-every 8000 --hist-layers 1 --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --ema 0.999 --amp fp16 --fast --distill runs/teacher11 --distill-form softmax --distill-weight 2.0 --end-bias --snap-evals 4"
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $C --seed 2 --i2v-dir runs/i2v_eng_tables --out runs/eg-t2 > runs/eg-t2.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/train_nn.py $ALL $C --seed 3 --i2v-dir runs/i2v_eng_tables --out runs/eg-t3 > runs/eg-t3.log 2>&1 &
# reference at the same scale: the all-events item2vec tables of this session (as nn-165 / nn-166)
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $C --seed 2 --i2v-dir runs/i2v_tables --out runs/iv11-t2 > runs/iv11-t2.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/train_nn.py $ALL $C --seed 3 --i2v-dir runs/i2v_tables --out runs/iv11-t3 > runs/iv11-t3.log 2>&1 &
wait
.venv/bin/python - <<'PY'
import json
for s in (2, 3):
    for tag, name in (("eg", "co-engagement"), ("iv11", "item2vec all events"), ("ac-t", "audience")):
        try:
            c = json.load(open(f"runs/ac-c{s}/run.json")); t = json.load(open(f"runs/{tag}{'' if tag.endswith('-t') else '-t'}{s}/run.json"))
            print(f"seed {s} {name:20s}: control {c['snap_val']:.5f} | treatment {t['snap_val']:.5f} | diff {t['snap_val'] - c['snap_val']:+.5f} (b {t['snap_val_b'] - c['snap_val_b']:+.5f})")
        except Exception as e:
            print("seed", s, name, "missing", e)
PY
echo ENGGATE_DONE >> runs/s19_markers.log
