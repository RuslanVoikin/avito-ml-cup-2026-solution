#!/bin/bash
# Step 0: the two environments and the open solution with our changes. Needs git, uv and the internet.
#   $WORK/venv-features   Python 3.12 + the package of solution 1 (our f5 columns, CPU)
#   $WORK/hivaze          github.com/hivaze/avito-personal-ranking-2026 at commit aeb69b7 + third_party/hivaze_changes, its own .venv (torch 2.11.0)
source "$(dirname "$0")/common.sh"
features_env() { uv venv --clear --python 3.12 "$WORK/venv-features" && uv pip install --python "$PYF" click==8.5.1 "$S1"; }
get_hivaze() {
  [ ! -e "$HZ" ] || { echo "$HZ exists already: remove it first"; return 1; }
  git clone --quiet "$HIVAZE_REPO" "$HZ" && git -C "$HZ" checkout --quiet "$HIVAZE_COMMIT" || return 1
  cp -r "$S3/third_party/hivaze_changes/avito_ranker" "$S3/third_party/hivaze_changes/configs" "$HZ/" || return 1
  git -C "$HZ" apply --check --reverse "$S3/third_party/hivaze_changes/hivaze_git_diff.patch"; }   # the copied files are exactly our recorded changes
hivaze_env() {   # the download of torch is large: three attempts
  local k; for k in 1 2 3; do (cd "$HZ" && UV_HTTP_TIMEOUT=300 uv sync --frozen --python 3.12 --no-group lab --no-group figures) && return 0; sleep 5; done; return 1; }
if [ "${DRY_RUN:-0}" != 1 ]; then
  for c in git uv; do command -v $c >/dev/null || { echo "missing: $c"; exit 1; }; done
  for d in train val test; do [ -d "$AVITO_DATA/$d/impressions" ] || { echo "no data at $AVITO_DATA/$d/impressions (set AVITO_DATA)"; exit 1; }; done
  mkdir -p "$WORK" || exit 1
  echo "free disk $(df -BG --output=avail "$WORK" | tail -1 | tr -d ' ') (a full run needs about 80 GB), RAM $(awk '/MemTotal/ {printf "%d GB", $2 / 1048576}' /proc/meminfo) (48 GB or more), card: $(nvidia-smi -i "$GPU" --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null)"
fi
step env_features features_env
step get_hivaze get_hivaze
step env_hivaze hivaze_env
step env_check env CUDA_VISIBLE_DEVICES="$GPU" "$PYH" -I -c "import torch, avito_ranker; print(torch.__version__); assert torch.cuda.is_available(), 'torch does not see the video card'"
