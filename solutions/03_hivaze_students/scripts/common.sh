# Shared settings of the scripts of solution 3. Edit the paths here or export them before running.
set -u
S3="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; S1="$(cd "$S3/../01_distill_nets" && pwd)"; PYD="$S3/scripts/py"
export AVITO_DATA="${AVITO_DATA:-/data/competition}"      # raw data as given by the organisers: {train,val,test}/{impressions,item_embeddings}
WORK="${AVITO_WORK:-/data/avito-hivaze}"                  # everything this solution writes: environments, features, models, predictions
GPU="${GPU:-0}"                                           # the video card
HOST_TABLE="${HOST_TABLE:-auto}"                          # 1 = the item table of train stays in host RAM (16 GB cards); auto = by the card's memory
KEEP="${KEEP:-0}"                                         # 1 = keep the intermediate files of step 1 (about 60 GB more)
THREADS="${THREADS:-12}"                                  # CPU threads of the feature builders
HIVAZE_REPO="${HIVAZE_REPO:-https://github.com/hivaze/avito-personal-ranking-2026}"; HIVAZE_COMMIT=aeb69b77d3c23fc5ce05d126a0899a65fe4e7027
# TRIAL=1: a check of the whole chain on a quarter of train with very short training. Its models are useless; it writes to $WORK-trial.
TRIAL="${TRIAL:-0}"; TRAIN_CHUNKS=8
if [ "$TRIAL" = 1 ]; then WORK="$WORK-trial"; TRAIN_CHUNKS="${TRIAL_CHUNKS:-2}"; fi
TRIAL_EPOCHS="${TRIAL_EPOCHS:-0.2}"; TRIAL_STEPS="${TRIAL_STEPS:-300}"

HZ="$WORK/hivaze"; PYF="$WORK/venv-features/bin/python"; PYH="$HZ/.venv/bin/python"; OUT="$WORK/predictions"
CHUNKS=(); for ((k = 0; k < TRAIN_CHUNKS; k++)); do CHUNKS+=("$(printf 'train_%03d_%03d' $((k * 64)) $((k * 64 + 63)))"); done
export AVITO_CHUNKS="${CHUNKS[*]}" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS="$THREADS" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONFAULTHANDLER=1
unset AVITO_ARCH AVITO_PATHS PYTHONPATH 2>/dev/null || true

TEACHERS_A="hz_t951 hz_t952"; TEACHERS_F="hz_t951f hz_t952f"
STUDENTS="hz_s961 hz_s962 hz_s961f hz_s962f hz_p961 hz_p962 hz_p961f hz_p962f"
recipe_of() {   # recipe_of MEMBER -> recipe name; the seed is the number in the member's name
  case $1 in
    hz_t*f) echo teacher_hard_label_noenc_f5n;; hz_t*) echo teacher_hard_label_noenc;;
    hz_s*f) echo student_wide_noenc_f5n_hzf5n;; hz_s*) echo student_wide_noenc_hzasis;;
    hz_p*f) echo student_popularity_light_noenc_f5n_hzf5n;; hz_p*) echo student_popularity_light_noenc_hzasis;;
  esac; }
seed_of() { echo "$1" | tr -dc 0-9; }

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
host_table_flag() {   # prints --host-table when the train item table (9.7 GB) should stay in host RAM
  local m
  case $HOST_TABLE in 1) echo --host-table;; 0) ;; *)
    m=$(nvidia-smi -i "$GPU" --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | tr -dc 0-9)
    [ "${m:-0}" -ge 23000 ] || echo --host-table;; esac; }
on_gpu() { env -C "$HZ" AVITO_HOST_INPUTS=1 CUDA_VISIBLE_DEVICES="$GPU" "$@"; }
drop_member() {   # the outputs of an interrupted attempt of one member (the trainer refuses to replace files)
  local r="${HZ:?}/artifacts/runs" m="${1:?}"
  rm -f "${r:?}/checkpoints/${m:?}.pt" "${r:?}/predictions/nn_${m:?}_trainonly_val.npy" "${r:?}/predictions/nn_${m:?}_trainonly_test.npy"; }
