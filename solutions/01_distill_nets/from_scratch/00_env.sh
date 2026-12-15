#!/bin/bash
# Step 0: the environment (Python 3.12, the package of solution 1, torch, gensim) and the two inputs taken from the archive. Needs uv and the internet.
source "$(dirname "$0")/common.sh"
make_env() {   # the download of torch is large: three attempts
  local k index=(); [ -n "$TORCH_INDEX" ] && index=(--index "$TORCH_INDEX")
  uv venv --clear --python 3.12 "$WORK/venv" || return 1
  for k in 1 2 3; do UV_HTTP_TIMEOUT=300 uv pip install --python "$PY" "${index[@]}" "$TORCH" click==8.5.1 gensim==4.4.0 "$S1" && return 0; sleep 5; done; return 1; }
links() {   # sample_submission of the organisers
  mkdir -p "$WORK/data" "$WORK/runs"
  ln -sfn "$(realpath "$AVITO_DATA")/sample_submission.parquet" "$WORK/sample_submission.parquet"; }
if [ "${DRY_RUN:-0}" != 1 ]; then
  command -v uv >/dev/null || [ -n "${VENV:-}" ] || { echo "missing: uv"; exit 1; }
  for d in train val test; do [ -d "$AVITO_DATA/$d/impressions" ] || { echo "no data at $AVITO_DATA/$d/impressions (set AVITO_DATA)"; exit 1; }; done
  [ -f "$AVITO_DATA/sample_submission.parquet" ] || { echo "no $AVITO_DATA/sample_submission.parquet"; exit 1; }
  mkdir -p "$WORK" || exit 1
  echo "free disk $(df -BG --output=avail "$WORK" | tail -1 | tr -d ' '), RAM $(awk '/MemTotal/ {printf "%d GB", $2 / 1048576}' /proc/meminfo), cards:"; nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
fi
[ -n "${VENV:-}" ] || step env make_env
step links links
t15_folder; i2v_folder
step env_check env CUDA_VISIBLE_DEVICES="${GPUS%% *}" "$PY" -I -c "
import torch, avito, lightgbm
x = torch.randn(256, 256, device='cuda'); print(torch.__version__, torch.cuda.get_device_name(), float((x @ x).sum()))"
