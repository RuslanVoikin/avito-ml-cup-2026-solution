# Session 18 (2026-11-10 18:35 UTC): HONEST CHECK of the item2vec gain + the overnight GPU-0 slot after the nn-160 re-run.
# The full-corpus item2vec (train + val + test latest histories) puts later histories of other users into the val vectors
# (val features see up to 7 days ahead, test features 0-3). Past-only item2vec = corpus of train histories only (nothing
# after 2026-09-19): iv-p2 / iv-p3, same small recipe / teacher-10 / seeds as the controls hg-c2 / hg-c3 and the
# full-corpus twins iv-t2 / iv-t3.
# PRE-REGISTERED (snap_val):
#   full_pass = iv-t{2,3} - hg-c{2,3} both > 0 and mean >= +0.0005;  past_pass = iv-p{2,3} - hg-c{2,3} both > 0, mean >= +0.0005
#   full_pass and past_pass and mean(past) >= 0.5 * mean(full) -> nn-164 = d192 4+3 SSL + i2v FULL tables, seed 201
#   past_pass otherwise                                       -> nn-164 with the PAST-ONLY tables, seed 201
#   neither                                                   -> nn-163 = d192 5+4 depth point, seed 302
#   nn-164 is paired with nn-159 (d192 control, seed 201, snap 0.39338); same 12-ep recipe. GPU 0 only after nn-160 ends.
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
C="--epochs 3 --eval-every 8000 --hist-layers 1 --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --ema 0.999 --amp fp16 --fast --distill runs/teacher10 --distill-form softmax --distill-weight 2.0 --end-bias --snap-evals 4"
until grep -q "^I2VPAST_BUILT" runs/s18_i2vpast_build.log 2>/dev/null; do sleep 60; done
until grep -q "^I2VGATE_DONE" runs/s18_i2vgate2.log 2>/dev/null; do sleep 60; done
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $C --seed 2 --i2v-dir runs/i2v_tables_past --out runs/iv-p2 > runs/iv-p2.log 2>&1
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $C --seed 3 --i2v-dir runs/i2v_tables_past --out runs/iv-p3 > runs/iv-p3.log 2>&1
CHOICE=$(.venv/bin/python - <<'PY'
import json
def snap(r, key="snap_val"):
    try:
        return json.load(open(f"runs/{r}/run.json"))[key]
    except Exception:
        return None
rows = {}
for s in (2, 3):
    c, t, p = snap(f"hg-c{s}"), snap(f"iv-t{s}"), snap(f"iv-p{s}")
    cb, tb, pb = snap(f"hg-c{s}", "snap_val_b"), snap(f"iv-t{s}", "snap_val_b"), snap(f"iv-p{s}", "snap_val_b")
    rows[s] = (None if None in (c, t) else t - c, None if None in (c, p) else p - c)
    import sys
    print(f"seed {s}: control {c} | full {t} (b {tb}) | past {p} (b {pb}) | d_full {rows[s][0]} | d_past {rows[s][1]}", file=sys.stderr)
full = [rows[s][0] for s in (2, 3)]; past = [rows[s][1] for s in (2, 3)]
ok = lambda d: None not in d and all(x > 0 for x in d) and sum(d) / 2 >= 0.0005
choice = "depth"
if ok(past) and ok(full) and sum(past) >= 0.5 * sum(full):
    choice = "full"
elif ok(past):
    choice = "past"
print(choice)
PY
)
echo "CHOICE $CHOICE"
until grep -q "^RERUN160_DONE" runs/s18_rerun160.log 2>/dev/null; do sleep 60; done; sleep 60
K="--amp fp16 --ema 0.999 --distill runs/teacher10 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 12 --fast --end-bias --snap-evals 6"
ARCH="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --hist-mask 0.15 --mask-aux 1.0"
case "$CHOICE" in
  full) CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $K $ARCH --cross-layers 4 --hist-layers 3 --d 192 --seed 201 --i2v-dir runs/i2v_tables --out runs/nn-164 > runs/nn-164.log 2>&1 ;;
  past) CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $K $ARCH --cross-layers 4 --hist-layers 3 --d 192 --seed 201 --i2v-dir runs/i2v_tables_past --out runs/nn-164 > runs/nn-164.log 2>&1 ;;
  *) CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $K $ARCH --cross-layers 5 --hist-layers 4 --d 192 --seed 302 --out runs/nn-163 > runs/nn-163.log 2>&1 ;;
esac
echo I2VPAST_DONE
