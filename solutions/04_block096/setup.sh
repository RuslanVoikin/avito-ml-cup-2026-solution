#!/bin/bash
# Environment and data of solution 4 in the layout of RUN.md, section 2: .venv (Python 3.11) and links to the data of the organisers.
#   AVITO_DATA=/data/competition bash setup.sh
set -eu
cd "$(dirname "$0")"; D="$(cd "${AVITO_DATA:?set AVITO_DATA to the folder with train/, val/, test/ and sample_submission.parquet}" && pwd)"
for s in train val test; do for d in impressions item_embeddings; do
  [ -d "$D/$s/$d" ] || { echo "missing: $D/$s/$d"; exit 1; }
  if [ -e "data/competition/$s/$d" ] && [ ! -L "data/competition/$s/$d" ]; then echo "data/competition/$s/$d is already here"; continue; fi
  mkdir -p "data/competition/$s"; ln -sfn "$D/$s/$d" "data/competition/$s/$d"; done; done
mkdir -p data/raw; [ -e data/raw/sample_submission.parquet ] && [ ! -L data/raw/sample_submission.parquet ] || ln -sfn "$D/sample_submission.parquet" data/raw/sample_submission.parquet
if [ ! -x .venv/bin/python ]; then
  if command -v uv >/dev/null 2>&1; then uv venv --seed --python 3.11 .venv; else python3.11 -m venv .venv; fi
fi
if command -v uv >/dev/null 2>&1; then uv pip install --python .venv/bin/python -r requirements.txt; else .venv/bin/pip install -r requirements.txt; fi
.venv/bin/python -c "import torch; print('torch', torch.__version__, 'sees the card:', torch.cuda.is_available())"
