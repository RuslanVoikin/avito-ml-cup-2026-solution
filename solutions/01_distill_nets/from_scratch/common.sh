# Shared settings of the from-scratch run of solution 1. Edit the paths here or export them before running.
set -u
FS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; S1="$(dirname "$FS")"; PYD="$FS/py"; RJ="$S1/manifests/run_json"
export AVITO_DATA="${AVITO_DATA:-/data/competition}"      # raw data as given by the organisers: {train,val,test}/{impressions,item_embeddings}
WORK="${AVITO_WORK:-/data/avito-distill}"                 # everything this run writes: environment, features, tables, models, predictions
PART1="${PART1_DIR:-}"                                    # extracted avito_archive_teacher15_item2vec.zip: runs/teacher15 and runs/i2v_model (see below)
GPUS="${GPUS:-0}"                                         # video cards, e.g. "0 1"
NETS_PER_GPU="${NETS_PER_GPU:-1}"                         # networks trained side by side on one card (we used 2 on 24 GB cards)
THREADS="${THREADS:-12}"                                  # CPU threads of the feature builders
TORCH="${TORCH:-torch==2.15.0}"; TORCH_INDEX="${TORCH_INDEX:-}"   # e.g. TORCH=torch==2.10.0 TORCH_INDEX=https://download.pytorch.org/whl/cu128
# TRIAL=1: a check of the whole chain on an eighth of train with half a minute of training per network. Its models are useless; it writes to
# $WORK-trial, trains one network per recipe and links the other members of the same recipe to it.
TRIAL="${TRIAL:-0}"; TRAIN_CHUNKS=8
CHUNK_FILES=64                                            # the 512 files of train are read in chunks of 64
if [ "$TRIAL" = 1 ]; then
  WORK="$WORK-trial"; TRAIN_CHUNKS="${TRIAL_CHUNKS:-1}"
  if [ "${TEACHER15:-}" = rebuild ]; then WORK="$WORK-scratch"; CHUNK_FILES="${TRIAL_FILES:-8}"       # no scores of the archive to match: a smaller chunk
  elif [ "${I2V_MODEL:-}" = rebuild ]; then WORK="$WORK-item2vec"; fi
fi
# I2V_MODEL: archive = the stored item2vec model (a link), rebuild = train it (other vectors, so every network is trained on them).
# Not set: what this $WORK already uses, archive at first.
if [ -z "${I2V_MODEL:-}" ]; then I2V_MODEL=archive; [ -d "$WORK/runs/i2v_model" ] && [ ! -L "$WORK/runs/i2v_model" ] && I2V_MODEL=rebuild; fi
own_t15() { [ -e "$WORK/runs/t15_scores" ] || { [ -d "$WORK/runs/teacher15" ] && [ ! -L "$WORK/runs/teacher15" ]; }; }       # this $WORK trains teacher 15
# TEACHER15: archive = the stored scores of teacher 15 (a link), rebuild = train its 52 networks (step 3a). Not set: what this $WORK already uses.
if [ -z "${TEACHER15:-}" ]; then TEACHER15=archive; own_t15 && TEACHER15=rebuild; fi
case "$TEACHER15" in archive|rebuild) ;; *) echo "TEACHER15 must be archive or rebuild, not $TEACHER15"; exit 1 ;; esac
case "$I2V_MODEL" in archive|rebuild) ;; *) echo "I2V_MODEL must be archive or rebuild, not $I2V_MODEL"; exit 1 ;; esac
TRIAL_MINUTES="${TRIAL_MINUTES:-0.5}"; TRIAL_ROUNDS="${TRIAL_ROUNDS:-30}"

PY="${VENV:-$WORK/venv}/bin/python"                       # VENV = an existing environment instead of the one of step 0
CHUNKS=(); for ((k = 0; k < TRAIN_CHUNKS; k++)); do CHUNKS+=("$(printf 'train_%03d_%03d' $((k * CHUNK_FILES)) $((k * CHUNK_FILES + CHUNK_FILES - 1)))"); done
export AVITO_CHUNKS="${CHUNKS[*]}" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS="$THREADS" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export AVITO_THREADS="$THREADS" POLARS_MAX_THREADS="$THREADS" NUMBA_NUM_THREADS="$THREADS" XFEAT_WORKERS="${XFEAT_WORKERS:-6}"
unset PYTHONPATH 2>/dev/null || true

# The scripts of solution 1 use paths relative to the current folder (data/compact, runs/...): every command runs in $WORK.
in_work() { env -C "$WORK" "$@"; }
each() { local flag=$1 c; shift; for c in "$@"; do printf -- '%s data/compact/%s ' "$flag" "$c"; done; }   # each --split val test
# step NAME COMMAND...: run once. Log: $WORK/logs/NAME.log; a finished step leaves $WORK/done/NAME and is skipped the next time.
step() {
  local name=$1 rc t; shift
  [ "${DRY_RUN:-0}" = 1 ] && { echo "$name :: $*"; return 0; }
  mkdir -p "$WORK/logs" "$WORK/done"
  [ -e "$WORK/done/$name" ] && { echo "$name: already done"; return 0; }
  t=$(date +%s); "$@" > "$WORK/logs/$name.log" 2>&1; rc=$?
  echo "$name exit $rc $(( $(date +%s) - t ))s $(date '+%d.%m %H:%M')"
  [ $rc = 0 ] || { tail -8 "$WORK/logs/$name.log"; echo "log: $WORK/logs/$name.log"; exit $rc; }
  touch "$WORK/done/$name"; }
# i2v_folder: $WORK/runs/i2v_model as I2V_MODEL asks for; one $WORK never mixes the two models
i2v_folder() {
  local d="$WORK/runs/i2v_model" t
  [ "${DRY_RUN:-0}" = 1 ] && return 0
  if [ "$I2V_MODEL" = archive ]; then
    [ -d "$d" ] && [ ! -L "$d" ] && { echo "$WORK uses its own item2vec model: take another AVITO_WORK for the stored one"; exit 1; }
    [ -f "$PART1/runs/i2v_model/vectors.npy" ] || { echo "no $PART1/runs/i2v_model/vectors.npy (set PART1_DIR to the extracted avito_archive_teacher15_item2vec.zip, or I2V_MODEL=rebuild)"; exit 1; }
    mkdir -p "$WORK/runs" && ln -sfn "$(realpath "$PART1")/runs/i2v_model" "$d" || exit 1
  else
    if [ -L "$d" ]; then
      for t in "$WORK"/done/multi_*; do [ -e "$t" ] && { echo "the tables of $WORK are built on the stored item2vec model: take another AVITO_WORK for a new one"; exit 1; }; done
      rm "$d" || exit 1                       # only the link: the archive is never written to
    fi
    mkdir -p "$d" || exit 1
  fi; }
# t15_folder: the same for $WORK/runs/teacher15 and TEACHER15
t15_folder() {
  local d="$WORK/runs/teacher15" c
  [ "${DRY_RUN:-0}" = 1 ] && return 0
  if [ "$TEACHER15" = archive ]; then
    own_t15 && { echo "$WORK trains its own teacher 15: take another AVITO_WORK for the stored one"; exit 1; }
    for c in "${CHUNKS[@]}"; do [ -f "$PART1/runs/teacher15/${c}_scores.npy" ] || { echo "no $PART1/runs/teacher15/${c}_scores.npy (set PART1_DIR to the extracted avito_archive_teacher15_item2vec.zip, or TEACHER15=rebuild)"; exit 1; }; done
    mkdir -p "$WORK/runs" && ln -sfn "$(realpath "$PART1")/runs/teacher15" "$d" || exit 1
  else
    if [ -L "$d" ]; then
      [ -e "$WORK/done/net_nn-184" ] && { echo "the networks of $WORK learn from the stored teacher 15: take another AVITO_WORK for a new one"; exit 1; }
      rm "$d" || exit 1                       # only the link: the archive is never written to
    fi
    mkdir -p "$WORK/runs/t15_scores" || exit 1
  fi; }
# lanes FUNCTION NAME...: the calls FUNCTION NAME GPU spread over the cards, NETS_PER_GPU at a time on each
lanes() {
  local fn=$1 cards=() g l n k pids=() bad=0; shift
  for ((k = 0; k < NETS_PER_GPU; k++)); do for g in $GPUS; do cards+=("$g"); done; done
  n=${#cards[@]}
  for ((l = 0; l < n; l++)); do
    ( k=0; for m in "$@"; do [ $((k % n)) = "$l" ] && { "$fn" "$m" "${cards[$l]}" || exit 1; }; k=$((k + 1)); done; exit 0 ) & pids+=($!)
  done
  for l in "${pids[@]}"; do wait "$l" || bad=1; done
  [ $bad = 0 ] || exit 1; }
nets() { python3 -I "$PYD/net_recipe.py" list "$RJ" "$1" $([ "$TRIAL" = 1 ] && echo --one-per-recipe); }       # names of a group: reference | base | polish
train_net() {   # train_net NAME GPU: one network with the recorded settings of manifests/run_json/NAME.json
  local m=$1 gpu=$2 extra=()
  [ "$TRIAL" = 1 ] && extra=(--trial-minutes "$TRIAL_MINUTES")
  step "net_$m" env OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES="$gpu" "$PY" -I "$PYD/net_recipe.py" train "$RJ/$m.json" --solution1 "$S1" --work "$WORK" "${extra[@]}"; }
