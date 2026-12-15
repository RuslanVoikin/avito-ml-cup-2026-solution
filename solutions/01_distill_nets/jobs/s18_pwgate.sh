# Session 18 gate (2026-11-10 19:00 UTC): UNNORMALIZED (POINTWISE) CROSS ATTENTION, --pointwise-cross: every cross
# (candidate -> history) block adds SiLU(q·k)/32 summed over the history keys through a zero-init output map next to the
# softmax (DIN arXiv 1706.06978, HSTU arXiv 2402.17152: the softmax drops HOW MANY history events match a candidate).
# Treatments pw-t2 / pw-t3, same small recipe / teacher-10 / seeds as the controls hg-c2 / hg-c3 (jobs/s18_hagegate.sh).
# Runs on GPU 0 next to the nn-160 re-run only: after jobs/s18_i2vpast.sh finished iv-p3, and each run starts only while
# nn-160 still has >= 40K steps left (so it never shares the GPU with the 12-epoch run that follows nn-160).
# PRE-REGISTERED: adopt if pw-t{2,3} - hg-c{2,3} > 0 on both seeds by snap_val and the mean >= +0.0005.
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
C="--epochs 3 --eval-every 8000 --hist-layers 1 --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --ema 0.999 --amp fp16 --fast --distill runs/teacher10 --distill-form softmax --distill-weight 2.0 --end-bias --snap-evals 4"
until [ -f runs/iv-p3/run.json ] && grep -q snap_val runs/iv-p3/run.json; do
  grep -q "^I2VPAST_DONE" runs/s18_i2vpast.log 2>/dev/null && break
  sleep 60
done
room() {  # nn-160 still running with >= 40K steps to go
  grep -q "^RERUN160_DONE" runs/s18_rerun160.log 2>/dev/null && return 1
  step=$(grep -o '"step": [0-9]*' runs/nn-160.log | tail -1 | grep -o '[0-9]*$')
  [ -n "$step" ] && [ "$step" -lt 255000 ]
}
for s in 2 3; do
  if room; then
    CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $C --seed $s --pointwise-cross --out runs/pw-t$s > runs/pw-t$s.log 2>&1
  else
    echo "skip pw-t$s: nn-160 too close to its end"
  fi
done
.venv/bin/python - <<'PY'
import json
for s in (2, 3):
    try:
        c = json.load(open(f"runs/hg-c{s}/run.json")); t = json.load(open(f"runs/pw-t{s}/run.json"))
        print(f"seed {s}: control {c['snap_val']:.5f} (b {c['snap_val_b']:.5f}) | pointwise {t['snap_val']:.5f} (b {t['snap_val_b']:.5f}) | diff {t['snap_val'] - c['snap_val']:+.5f} (b {t['snap_val_b'] - c['snap_val_b']:+.5f})")
    except Exception as e:
        print("seed", s, "missing", e)
PY
echo PWGATE_DONE
