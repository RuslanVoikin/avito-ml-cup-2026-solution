#!/bin/bash
# Step 2 (CPU, up to ~45 GB of RAM): flat arrays and the pre-computed inputs of the open solution + our 19 columns in its feature cache.
source "$(dirname "$0")/common.sh"
link_data() {   # the raw data under the names the open solution expects; a trial sees only the first parquet parts of train
  local c="$HZ/artifacts/data/competition" f; mkdir -p "$c" "$HZ/artifacts/data/raw" "$HZ/artifacts/feature_cache" "$HZ/artifacts/exploration"
  ln -sfn "$(realpath "$AVITO_DATA/val")" "$c/val"; ln -sfn "$(realpath "$AVITO_DATA/test")" "$c/test"
  if [ "$TRIAL" = 1 ]; then
    mkdir -p "$c/train/impressions"; ln -sfn "$(realpath "$AVITO_DATA/train/item_embeddings")" "$c/train/item_embeddings"
    ls "$AVITO_DATA"/train/impressions/part-*.parquet | sort | head -n $((TRAIN_CHUNKS * 64)) | while read -r f; do ln -sf "$(realpath "$f")" "$c/train/impressions/"; done
  else ln -sfn "$(realpath "$AVITO_DATA/train")" "$c/train"; fi; }
family() { (cd "$HZ" && "$PYH" scripts/02_build_features.py "$@" --threads "$THREADS"); }
step link_data link_data
step flatten env -C "${HZ:-/}" "$PYH" scripts/01_flatten.py --threads "$THREADS"
step f5_to_hivaze "$PYH" -I "$PYD/f5_to_hivaze.py" --jobs "$S3/jobs/box/hivaze" --work "$WORK"
if [ "$KEEP" != 1 ] && [ "${DRY_RUN:-0}" != 1 ]; then      # the columns are in the feature cache now
  for c in "${CHUNKS[@]}"; do rm -f "${WORK:?}/compact/${c:?}"/*.npy "${WORK:?}/xfeat_f5r/${c:?}_x.npy" "${WORK:?}/xfeat_f5n/${c:?}_x.npy"; done; fi
for f in counts covisitation context exposure; do step "features_$f" family $f; done
step features_exploration family exploration --refit-proxy --overwrite      # a new position model: LightGBM with 40 threads is not bit-for-bit repeatable
