#!/usr/bin/env bash
# Prepare a fresh Linux box (vast.ai / Kaggle) for this project.
# Usage, from the project root copied to the box:
#   bash scripts/setup_remote.sh https://storage.yandexcloud.net/avitotech-mlcup-2026/competition.zip
#   bash scripts/setup_remote.sh /path/to/competition.zip
set -euo pipefail

SOURCE=${1:?URL or path of competition.zip}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
[ -d .venv ] || uv venv --python 3.12 .venv
VIRTUAL_ENV=.venv uv pip install click torch gensim -e .  # torch: the image has it only in the system python; gensim: item2vec (scripts/build_item2vec.py)

mkdir -p data
ZIP=$SOURCE
if [[ $SOURCE == http* ]]; then
    ZIP=data/competition.zip
    command -v aria2c >/dev/null || (apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq aria2) || true
    if command -v aria2c >/dev/null; then
        # Parallel ranged connections: a single stream from object storage is slow on many hosts.
        aria2c -c -x 16 -s 16 -k 64M --file-allocation=none --summary-interval=60 --console-log-level=warn \
            -d data -o competition.zip "$SOURCE"
    else
        curl -L --fail --retry 10 --retry-delay 5 -C - -o "$ZIP" "$SOURCE"
    fi
fi
if [ ! -f data/competition/test/item_embeddings/data.meta ]; then
    python3 -I - "$ZIP" <<'EOF'
import sys, zipfile
zipfile.ZipFile(sys.argv[1]).extractall("data")
EOF
fi
cp -n data/competition/sample_submission.parquet sample_submission.parquet

# Train is converted in 8 chunks of 64 parts to bound memory (~1/8 of train each).
SPLITS=(--split val --split test)
for first in $(seq 0 64 511); do
    SPLITS+=(--split "train:${first}-$((first + 63))")
done
OPENBLAS_NUM_THREADS=1 .venv/bin/python -I scripts/prepare.py --data data/competition --out data/compact "${SPLITS[@]}"
