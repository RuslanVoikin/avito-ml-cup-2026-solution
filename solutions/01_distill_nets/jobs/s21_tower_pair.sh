#!/bin/bash
# DRAFT for 2026-11-15 (2026-11-14, not launched): the exposure two-tower
# model as a ranker input. 1. train it on GPU 0 (all splits, 2 epochs, 2-fold out-of-fold row scores + the all-data model);
# 2. --i2v-dir tables of its ID vectors (the collaborative residual beyond content); 3. CUDA smoke; 4. a twin pair on the
# morning's base: control = BASE views, treatment = BASE + the tower view (own has-flag) + the out-of-fold tower score as
# an --xfeat-dir column; seeds 1501 / 1502, teacher-16, one per GPU; 5. r25 read-out (supported: pooled log-rank t >= 2,
# NDCG >= 0). Markers "TOWER ...".
#   BASE="--i2v-dir runs/multi_clean_tables" BASEFLAGS=1 setsid nohup bash jobs/s21_tower_pair.sh > runs/s21_tower_pair.out 2>&1 < /dev/null &
# BASE / BASEFLAGS follow the exposure pair's verdict (supported: the twins' three views + --i2v-flags 3 --i2v-cos ...).
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "TOWER $*" >> runs/s19_markers.log; }
free_gb() { df -BG --output=avail /workspace | tail -1 | tr -dc '0-9'; }
BASE=${BASE:-"--i2v-dir runs/multi_clean_tables"}; BASEFLAGS=${BASEFLAGS:-1}
SPLITS=$(ls -d data/compact/train_*_* | tr '\n' ' ')" data/compact/val data/compact/test"
SPL=$(for d in $SPLITS; do printf -- "--split %s " "$d"; done)
log "start (base: $BASE; $(free_gb) GB free)"
# 1. the tower (GPU 0, both GPUs idle at this point)
if [ ! -f runs/exptower/id/vectors.npy ]; then
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_exposure_tower.py $SPL --out runs/exptower --epochs 2 --batch 8192 \
    --device cuda --folds 2 --score-dir runs/exptower_oof > runs/exptower.log 2>&1 || { log "FAILED: tower (runs/exptower.log)"; exit 1; }
fi
log "tower trained: $(grep -o 'final_loss.*' runs/exptower/run.json | head -c 40); OOF score files $(ls runs/exptower_oof/*_x.npy | wc -l)"
# 2. tables of the ID vectors (64-d) for candidates and history items
mkdir -p runs/exptower_tables runs/exptower_logs
for d in $SPLITS; do
  nice -n 5 .venv/bin/python -I scripts/build_i2v_tables.py runs/exptower/id runs/exptower_tables "$d" > "runs/exptower_logs/$(basename "$d").log" 2>&1 &
done
wait
[ "$(ls runs/exptower_tables/*_i2v.npz 2>/dev/null | wc -l)" = 10 ] || { log "FAILED: tower tables"; exit 1; }
[ "$(free_gb)" -ge 5 ] || { log "STOP: only $(free_gb) GB free after the tower tables"; exit 1; }
log "tower tables built ($(free_gb) GB free); val: $(grep -o 'candidates with a vector [0-9.]*' runs/exptower_logs/val.log)"
# 3. smoke + 4. twins
N_BASE_VIEWS=$(echo "$BASE" | sed -n 's/.*--i2v-dir \([^ ]*\).*/\1/p' | tr ',' '\n' | wc -l)
TREAT_VIEWS="$(echo "$BASE" | sed "s|--i2v-dir \([^ ]*\)|--i2v-dir \1,runs/exptower_tables|") --i2v-flags $((N_BASE_VIEWS + 1))"
TREAT_VIEWS=$(echo "$TREAT_VIEWS" | sed "s/--i2v-flags $BASEFLAGS //")   # one --i2v-flags only (the base's is replaced)
TRAIN=$(ls -d data/compact/train_*_* | tr '\n' ' ')
ALL=$(for d in $TRAIN; do printf -- "--train %s " "$d"; done)
K="--amp fp16 --ema 0.999 --distill runs/teacher16 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 12 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states"
COMMON="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --hist-mask 0.15 --mask-aux 1.0"
EBP=""; grep -q "^verdict: supported" runs/t16_end_by_page_readout.txt 2>/dev/null && EBP="--end-by-page"
CTRL_FLAGS=""; [ "$BASEFLAGS" -gt 1 ] && CTRL_FLAGS="--i2v-flags $BASEFLAGS"
run() {  # run <gpu> <out> <seed> <views ...>
  gpu=$1; out=$2; seed=$3; shift 3
  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -I scripts/train_nn.py $ALL $K "$@" --cross-layers 4 --hist-layers 3 --d 192 $COMMON $EBP --seed "$seed" --out "runs/$out" > "runs/$out.log" 2>&1
}
rm -rf runs/smoke-tower
KS="${K/--eval-every 8000/--eval-every 300}"
CUDA_VISIBLE_DEVICES=0 timeout 1800 .venv/bin/python -I scripts/train_nn.py --train data/compact/train_000_063 $KS $TREAT_VIEWS --xfeat-dir runs/exptower_oof --max-minutes 3 --cross-layers 4 --hist-layers 3 --d 192 $COMMON $EBP --seed 1 --out runs/smoke-tower > runs/smoke-tower.log 2>&1 \
  || { log "STOP: CUDA smoke failed (runs/smoke-tower.log)"; exit 1; }
rm -rf runs/smoke-tower
log "smoke OK; control: $BASE $CTRL_FLAGS | treatment: $TREAT_VIEWS + --xfeat-dir runs/exptower_oof"
[ -e runs/nn-209 ] || run 0 nn-209 1501 $BASE $CTRL_FLAGS &
sleep 60
[ -e runs/nn-210 ] || run 1 nn-210 1501 $TREAT_VIEWS --xfeat-dir runs/exptower_oof &
wait
.venv/bin/python -I runs/proposals/r25_pair_readout.py data/compact/val --name exposure-tower \
  --pair runs/nn-209/val_scores_snap.npy,runs/nn-210/val_scores_snap.npy > runs/tower_pair_readout.txt 2>&1
log "read-out: $(grep -o '^verdict: .*' runs/tower_pair_readout.txt | tail -1)"
log DONE
