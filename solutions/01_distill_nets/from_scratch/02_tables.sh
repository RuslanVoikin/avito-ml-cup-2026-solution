#!/bin/bash
# Step 2 (CPU): behavioural item vectors (item2vec, with I2V_MODEL=rebuild newly trained, + audience) and the tables with the vectors of every split.
source "$(dirname "$0")/common.sh"
ALL=("${CHUNKS[@]}" val test); SPL=$(each --split "${ALL[@]}")
if [ "$I2V_MODEL" = rebuild ]; then bash "$FS/02a_item2vec.sh" || exit 1; else i2v_folder; fi
AUD="$S1/scripts/build_audience.py"
step audience in_work "$PY" -I "$AUD" $SPL --out runs/aud_model
step audience_clean in_work "$PY" -I "$AUD" $SPL --out runs/aud5_clean_model --drop-shown
step audience_small in_work "$PY" -I "$AUD" $SPL --out runs/aud_small_model --min-count 1 --max-count 4 --count-col --drop-shown --cand-vocab
for s in "${ALL[@]}"; do
  step "multi_tables_$s" in_work "$PY" -I "$S1/scripts/build_multi_tables.py" runs/multi_tables runs/i2v_model,runs/aud_model "data/compact/$s"
  step "multi_clean_tables_$s" in_work "$PY" -I "$S1/scripts/build_multi_tables.py" runs/multi_clean_tables runs/i2v_model,runs/aud5_clean_model "data/compact/$s"
  step "aud_small_tables_$s" in_work env CAND_ONLY=1 "$PY" -I "$S1/scripts/build_i2v_tables.py" runs/aud_small_model runs/aud_small_tables "data/compact/$s"
done
