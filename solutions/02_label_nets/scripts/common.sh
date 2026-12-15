# Shared settings of the scripts. Edit the paths here (or export them before running).
set -u
SOL="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export AVITO_DATA="${AVITO_DATA:-/data/competition}"            # raw data: competition/{train,val,test,...} as given by the organisers
export AVITO_CACHE="${AVITO_CACHE:-/data/avito-cache}"          # feature caches (~45 GB, a fast local disk)
export AVITO_VALIDATION="${AVITO_VALIDATION:-/data/avito-validation}"  # val labels and the user folds (small)
export PY="${PY:-python}"                                       # python of the environment from requirements.txt
export PYTHONPATH="$SOL/code" PYTHONFAULTHANDLER=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$SOL/code"
mkdir -p runs/logs
step() { local name=$1; shift; [ "${DRY_RUN:-0}" = 1 ] && { echo "$name :: $*"; return 0; }; local t=$(date +%s); "$@" > runs/logs/$name.log 2>&1; local rc=$?; echo "$name exit $rc $(( $(date +%s) - t ))s $(date '+%d.%m %H:%M')"; [ $rc = 0 ] || { tail -5 runs/logs/$name.log; exit $rc; }; }
# a model of the L recipe: trunk (constant learning rate, checkpoint at 6.4 epochs) -> branch (decay 1.6 epochs from the checkpoint, test predictions)
train_model() {   # train_model NAME "FLAGS" SEED   -> runs/NAME-trunk, runs/NAME-trunk-ckpt/ckpt-6.4.pt, runs/NAME-b8
  local n=$1 flags=$2 seed=$3
  [ -f runs/$n-trunk-ckpt/ckpt-6.4.pt ] || step $n-trunk $PY train_nn.py --name $n-trunk $flags --seed $seed --schedule constant --epochs 13 --save-at 6.4 --val-every 1
  [ -f runs/$n-b8/submission.parquet ] || step $n-b8 $PY train_nn.py --name $n-b8 $flags --seed $seed --resume runs/$n-trunk-ckpt/ckpt-6.4.pt --decay-epochs 1.6 --val-every 1 --test
}
finetune() {      # finetune NAME   -> runs/NAME-b8-ft-e4: 5-fold out-of-fold val file + a model fine-tuned on all val labels -> test predictions
  [ -f runs/$1-b8-ft-e4/submission.parquet ] || step $1-b8-ft-e4 $PY finetune_val.py --name $1-b8-ft-e4 --init $1-b8 --epochs 4 --learning-rate 1e-4
}
# the flags of the recipes (exactly the training commands of the models in the submission)
BASE="--size L --mode full --norm-inputs --cached-summary --fused --dropout 0.0 --collab collab3 --attention-bias --pair-learned --self-bias --next-weight 0.3 --future --max-feeds 256 --ple quantile --compact-table --pair-ple --host-table --pair-projections 2 --next-positives 2 --future-variant p --graphs --extra-columns itemnb"
ES6="$BASE --item-stats 2 --weight-decay 0.03"                                      # teacher seeds (width 128, no teacher)
KD="--width 192 --weight-decay 0.01 --teacher teacherL8 --teacher-weight 0.5"         # students: distillation from teacherL8
KDP="$BASE $KD"                                                                      # KDP: student without the item-statistics input
AUX="$BASE --item-stats 2 $KD --aux-position 0.3 --aux-listwise"                     # AUX: + production-order auxiliary head
DNX="$BASE --item-stats 2 $KD --causal-layers 2 --dense-next 0.3"                    # DNX: + causal history encoder, dense next-event loss
AXD="$BASE --item-stats 2 $KD --aux-position 0.3 --aux-listwise --causal-layers 2 --dense-next 0.3"   # AXD: both
