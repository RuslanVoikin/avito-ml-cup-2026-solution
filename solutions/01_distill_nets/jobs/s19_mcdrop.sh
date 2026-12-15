# Session 19 add-on (2026-11-11 ~08:40 UTC): MC-DROPOUT test-time averaging. CPU check on 600 val feeds (nn-159):
# deterministic 0.39178 vs mean of 2 / 4 / 8 dropout passes +0.0061 / +0.0047 / +0.0031 (se ≈ 0.002-0.003).
# Full-val check after gen-11: nn-159 val with --mc-dropout 8 vs its deterministic final-model val 0.39381 (nn-159-tr).
# PRE-REGISTERED: if MC-8 - deterministic >= +0.001, rescore val + test with MC-8 for nn-159 / 162 / 163 / 165-168
# (runs/<r>-mc8) for MC versions of tomorrow's blends; otherwise stop.
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "^GEN11_DONE" runs/s19_markers.log 2>/dev/null; do sleep 60; done; sleep 120
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/rescore_nn.py --run runs/nn-159 --skip-test --mc-dropout 8 --batch-size 128 --out runs/nn-159-mc8val > runs/nn-159-mc8val.log 2>&1
GAIN=$(.venv/bin/python - <<'PY'
import json
mc = json.load(open("runs/nn-159-mc8val/run.json"))["val"]; det = json.load(open("runs/nn-159-tr/run.json"))["val"]
print(f"{mc - det:+.5f}")
PY
)
echo "MC8_GAIN $GAIN" >> runs/s19_markers.log
if .venv/bin/python -c "import sys; sys.exit(0 if float('$GAIN') >= 0.001 else 1)"; then
  lane() { gpu=$1; shift; for r in "$@"; do CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -I scripts/rescore_nn.py --run runs/$r --mc-dropout 8 --batch-size 128 --out runs/$r-mc8 > runs/$r-mc8.log 2>&1; done; }
  lane 0 nn-159 nn-163 nn-165 nn-167 &
  lane 1 nn-162 nn-166 nn-168 &
  wait
fi
echo MCDROP_DONE >> runs/s19_markers.log
