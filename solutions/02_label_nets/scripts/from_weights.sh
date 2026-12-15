#!/bin/bash
# The submission from the shipped weights (weights/<model>/model.pt): needs the caches of step 1 (01_caches.sh), ~10 min on a GPU.
# Copies the weights to code/runs/, predicts test with each model (predict.py), blends (blend.py), compares with the sent file.
source "$(dirname "$0")/common.sh"
[ -d "$SOL/weights" ] || { echo "missing: $SOL/weights (the weights are not part of this code repository, see README.md)"; exit 1; }
for d in "$SOL"/weights/*/; do n=$(basename "$d"); mkdir -p runs/$n; for f in "$d"/*; do [ -f runs/$n/$(basename "$f") ] || cp "$f" runs/$n/; done; done
step predict $PY predict.py $(ls "$SOL/weights")
bash "$SOL/scripts/05_blend.sh"
