# Session 18 gate (2026-11-10): HISTORY DATING as an NN input (--hist-age-dir: bucket of the upper bound of each history
# event's age, from listing creation times recovered via f4). Small recipe (1 history layer, item tower 4x/3, cross-head 2,
# end-bias, KD w 2 from teacher-10, 3 epochs, snapshots of the last 4 evals), paired seeds 2 / 3: control vs dating.
# PRE-REGISTERED: adopt if treatment - control > 0 on both seeds by snap_val and the mean >= +0.0005 (b not negative).
# Runs on GPU 1 after nn-159 and nn-161 have finished.
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until [ -f runs/hist_age/hist_bound_test.npy ] && [ -f runs/nn-159/test_scores.npy ] && [ -f runs/nn-161/test_scores.npy ] \
      && ! pgrep -f "[t]rain_nn.py.*--out runs/nn-159$" > /dev/null && ! pgrep -f "[t]rain_nn.py.*--out runs/nn-161$" > /dev/null; do sleep 60; done
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
C="--epochs 3 --eval-every 8000 --hist-layers 1 --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --ema 0.999 --amp fp16 --fast --distill runs/teacher10 --distill-form softmax --distill-weight 2.0 --end-bias --snap-evals 4"
for seed in 2 3; do
  CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/train_nn.py $ALL $C --seed $seed --out runs/hg-c$seed > runs/hg-c$seed.log 2>&1 &
  CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/train_nn.py $ALL $C --seed $seed --hist-age-dir runs/hist_age --out runs/hg-t$seed > runs/hg-t$seed.log 2>&1 &
  wait
done
.venv/bin/python - <<'PY'
import json
for s in (2, 3):
    try:
        c = json.load(open(f"runs/hg-c{s}/run.json")); t = json.load(open(f"runs/hg-t{s}/run.json"))
        print(f"seed {s}: control {c['snap_val']:.5f} (b {c['snap_val_b']:.5f}) | dating {t['snap_val']:.5f} (b {t['snap_val_b']:.5f}) | diff {t['snap_val'] - c['snap_val']:+.5f} (b {t['snap_val_b'] - c['snap_val_b']:+.5f})")
    except Exception as e:
        print("seed", s, "missing", e)
PY
echo HAGEGATE_DONE
