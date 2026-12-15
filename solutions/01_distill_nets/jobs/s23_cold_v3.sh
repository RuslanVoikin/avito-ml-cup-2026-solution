#!/bin/bash
# v3 family (written 11-14 ~23:00 UTC; launched 11-15). Replaces jobs/s21_cold_family_v2.sh after the night findings of 11-15:
#   * the TOWER arm is dropped: exposure-derived views add nothing to ranking (within-group AUCs equal to their references)
#     and carry a calibration bias against new listings (exposure pair: plain +0.00039, but no-pc +0.0050 / pc −0.0199);
#   * nbrx stays: the neighbour-CF scalars [has, within-cold z of cos(u, unit(P − u))] of cold candidates as a student INPUT,
#     train chunks with --group-feeds 20000 (test-like pools). Its gain should sit on feeds whose contact is a post-cutoff
#     listing, which weigh 1.5–1.8x more on test (B predicts pc share 0.28 public / 0.33 private vs val 0.185).
# LAUNCHED 11-15 ~06:10 UTC with a separate decision, after the CU read-outs: cos SUPPORTED (log-rank t +2.24) → --i2v-cos 64:192
# in every arm; usercond "no evidence" (+0.0006, t +0.41) → X = usercond ANYWAY (2 x 2 nbrx x usercond): a second test of
# usercond (4 pairs pooled with CU) and architecture diversity for the blend at the same cost as a second seed. Seed 1801 for
# all four (CU used 1701 → no replicate of nn-232 / nn-234).
# nn-241 (-, -), nn-242 (nbrx, -), nn-243 (-, X), nn-244 (nbrx, X). Read-outs: r25 log-rank + pair_pc_split (pc axis) for nbrx
# (241→242, 243→244) and X (241→243, 242→244). Every new student also gets the pc calibration check (postcut_calib.py) locally.
# Markers "COLD3 ...". Tables / features in /dev/shm/cold (rebuilt if the box stops; ≈ 46 GB for the 8 train chunks).
#   setsid nohup bash jobs/s23_cold_v3.sh > runs/s23_cold_v3.out 2>&1 < /dev/null &
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "COLD3 $*" >> runs/s19_markers.log; }
BASE=${BASE:-"--i2v-dir runs/multi_clean_tables"}
SPLITS=$(ls -d data/compact/train_*_* | tr '\n' ' ')" data/compact/val data/compact/test"
SPL=$(for d in $SPLITS; do printf -- "--split %s " "$d"; done)
SHM=/dev/shm/cold
mkdir -p $SHM
COS=""; grep -q "^verdict: supported" runs/cu_cos_readout.txt 2>/dev/null && COS="--i2v-cos 64:192"
XMODE=usercond; X="--user-film --ua-prod 64:192"; S1=1801; S2=1801   # see header: usercond as factor 2 regardless of its CU verdict
log "start (base: $BASE; cos: ${COS:-off}; X: $XMODE; /dev/shm free $(df -BG --output=avail /dev/shm | tail -1 | tr -dc '0-9') GB; disk $(df -BG --output=avail /workspace | tail -1 | tr -dc '0-9') GB)"
# 1. pseudo-audience numerator tables with test-like group pools for the train chunks, then the two nbr scalars
[ "$(ls $SHM/pseudoaud/*_i2v.npz 2>/dev/null | wc -l)" = 10 ] || CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/build_pseudo_audience.py \
    --multi runs/multi_clean_tables --out $SHM/pseudoaud $SPL --device cuda --knn 10 --lam 20 --numerator --group-feeds 20000 > runs/cold3_pseudoaud.log 2>&1
[ "$(ls $SHM/pseudoaud/*_i2v.npz 2>/dev/null | wc -l)" = 10 ] || { log "FAILED: pseudo-audience tables (runs/cold3_pseudoaud.log)"; exit 1; }
nice -n 5 .venv/bin/python -I scripts/build_nbr_xfeat.py $SHM/pseudoaud $SHM/nbrx $SPLITS > runs/cold3_nbrx.log 2>&1 \
  || { log "FAILED: nbr features (runs/cold3_nbrx.log)"; exit 1; }
log "nbrx ready: $(grep '^val:' runs/cold3_nbrx.log | head -1)"
# 2. the four students
V00="$BASE $COS"
V01="$BASE $COS --xfeat-dir $SHM/nbrx"
TRAIN=$(ls -d data/compact/train_*_* | tr '\n' ' ')
ALL=$(for d in $TRAIN; do printf -- "--train %s " "$d"; done)
K="--amp fp16 --ema 0.999 --distill runs/teacher16 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 12 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states"
COMMON="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --hist-mask 0.15 --mask-aux 1.0"
EBP=""; grep -q "^verdict: supported" runs/t16_end_by_page_readout.txt 2>/dev/null && EBP="--end-by-page"
run() {  # run <gpu> <out> <seed> [options]
  gpu=$1; out=$2; seed=$3; shift 3
  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -I scripts/train_nn.py $ALL $K "$@" --cross-layers 4 --hist-layers 3 --d 192 $COMMON $EBP --seed "$seed" --out "runs/$out" > "runs/$out.log" 2>&1
}
KS="${K/--eval-every 8000/--eval-every 300}"
rm -rf runs/smoke-cold3
CUDA_VISIBLE_DEVICES=0 timeout 1800 .venv/bin/python -I scripts/train_nn.py --train data/compact/train_000_063 $KS $V01 $X --max-minutes 3 --cross-layers 4 --hist-layers 3 --d 192 $COMMON $EBP --seed 1 --out runs/smoke-cold3 > runs/smoke-cold3.log 2>&1 \
  || { log "STOP: CUDA smoke of the full arm failed (runs/smoke-cold3.log)"; exit 1; }
rm -rf runs/smoke-cold3
log "smoke OK; starting nn-241..244"
[ -e runs/nn-241 ] || run 0 nn-241 $S1 $V00 &
sleep 60; [ -e runs/nn-242 ] || run 1 nn-242 $S1 $V01 &
sleep 60; [ -e runs/nn-243 ] || run 0 nn-243 $S2 $V00 $X &
sleep 60; [ -e runs/nn-244 ] || run 1 nn-244 $S2 $V01 $X &
wait
R=runs/proposals/r25_pair_readout.py; P=runs/proposals/pair_pc_split.py
NB="--pair runs/nn-241/val_scores_snap.npy,runs/nn-242/val_scores_snap.npy --pair runs/nn-243/val_scores_snap.npy,runs/nn-244/val_scores_snap.npy"
.venv/bin/python -I $R data/compact/val --name nbrx $NB > runs/cold3_nbrx_readout.txt 2>&1
.venv/bin/python -I $P --name nbrx $NB >> runs/cold3_nbrx_readout.txt 2>&1
if [ "$XMODE" = usercond ]; then
  XP="--pair runs/nn-241/val_scores_snap.npy,runs/nn-243/val_scores_snap.npy --pair runs/nn-242/val_scores_snap.npy,runs/nn-244/val_scores_snap.npy"
  .venv/bin/python -I $R data/compact/val --name usercond $XP > runs/cold3_usercond_readout.txt 2>&1
  .venv/bin/python -I $P --name usercond $XP >> runs/cold3_usercond_readout.txt 2>&1
  log "usercond read-out: $(grep -o '^verdict: .*' runs/cold3_usercond_readout.txt | tail -1)"
fi
log "nbrx read-out: $(grep -o '^verdict: .*' runs/cold3_nbrx_readout.txt | tail -1); pc axis: $(grep -A1 '^pooled' runs/cold3_nbrx_readout.txt | tail -1 | tr -s ' ')"
log DONE
