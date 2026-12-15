# train_member MEMBER: one teacher or student with the recipe and the seed of its name (sourced by 03_teachers.sh and 04_students.sh)
_train() {
  local m=$1 more=(); [ "$TRIAL" = 1 ] && more=(--epochs "$TRIAL_EPOCHS")
  drop_member "$m"
  on_gpu "$PYH" -I "$PYD/run_low_memory.py" $(host_table_flag) scripts/04_train_member.py "configs/recipes/$(recipe_of "$m").toml" \
    --seed "$(seed_of "$m")" --member "$m" --device cuda:0 ${more[@]+"${more[@]}"}; }
train_member() {
  if [ "${DRY_RUN:-0}" = 1 ]; then echo "train_$1 :: 04_train_member.py $(recipe_of "$1") --seed $(seed_of "$1")"; else step "train_$1" _train "$1"; fi; }
