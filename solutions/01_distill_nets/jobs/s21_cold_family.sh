#!/bin/bash
# BEFORE LAUNCH (11-14 evening): the fill tables need the per-feed-group pool (build_pseudo_audience.py --group-feeds ~28000,
# not built yet; runs/EXPERIMENTS.md 'Consequence for the trainable fill arm'). --global-pool below is density-consistent but
# worth only 0.4x of the split pool post-hoc; the plain split pool is 12x denser in train than in test. Check GpuSplit memory
# for the larger per-(group, item) tables first.
# DRAFT for 2026-11-15 (2026-11-14, not launched; supersedes jobs/s21_tower_pair.sh when both cold-start arms
# go): 2 x 2 "exposure tower view" x "pseudo-audience fill" on one control, teacher-16, seed 1601, two per GPU (~8.5 h).
#   tower = BASE + runs/exptower_tables (ID residual vectors, own flag) + OOF tower score (--xfeat-dir)
#   fill  = BASE + pseudo-audience view with --i2v-loo <k> --i2v-fill 0:<k>:64 (cold items: LOO of P = exposure sum + 20 x the
#           K-10 neighbour audience, renormalized, in the multi audience slot; scripts/build_pseudo_audience.py --numerator --global-pool: neighbours from ONE warm pool of all splits, so train and test priors have the same density)
# nn-211 (-, -), nn-212 (tower, -), nn-213 (-, fill), nn-214 (tower, fill). Read-outs (r25): tower = 211->212, 213->214;
# fill = 211->213, 212->214. Tables live in /dev/shm (RAM; the disk is full of tonight's tables; rebuilt if the box stops).
# Needs the PUSHED nn.py / train_nn.py / rescore_nn.py with --i2v-fill and scripts/train_exposure_tower.py v3. Markers "COLD ...".
#   BASE="--i2v-dir runs/multi_clean_tables" setsid nohup bash jobs/s21_cold_family.sh > runs/s21_cold_family.out 2>&1 < /dev/null &
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "COLD $*" >> runs/s19_markers.log; }
BASE=${BASE:-"--i2v-dir runs/multi_clean_tables"}
SPLITS=$(ls -d data/compact/train_*_* | tr '\n' ' ')" data/compact/val data/compact/test"
SPL=$(for d in $SPLITS; do printf -- "--split %s " "$d"; done)
SHM=/dev/shm/cold
mkdir -p $SHM
log "start (base: $BASE; /dev/shm free $(df -BG --output=avail /dev/shm | tail -1 | tr -dc '0-9') GB)"
# 1. tower (GPU 0) and pseudo-audience tables (GPU 1) in parallel
( [ -f $SHM/exptower/id/vectors.npy ] || CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_exposure_tower.py $SPL --out $SHM/exptower \
    --epochs 2 --batch 8192 --device cuda --folds 2 --score-dir $SHM/exptower_oof > runs/cold_tower.log 2>&1 ) &
( [ "$(ls $SHM/pseudoaud/*_i2v.npz 2>/dev/null | wc -l)" = 10 ] || CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/build_pseudo_audience.py \
    --multi runs/multi_clean_tables --out $SHM/pseudoaud $SPL --device cuda --knn 10 --lam 20 --numerator --global-pool > runs/cold_pseudoaud.log 2>&1 ) &
wait
[ -f $SHM/exptower/id/vectors.npy ] && [ "$(ls $SHM/exptower_oof/*_x.npy 2>/dev/null | wc -l)" = 10 ] || { log "FAILED: tower (runs/cold_tower.log)"; exit 1; }
[ "$(ls $SHM/pseudoaud/*_i2v.npz 2>/dev/null | wc -l)" = 10 ] || { log "FAILED: pseudo-audience tables (runs/cold_pseudoaud.log)"; exit 1; }
for d in $SPLITS; do
  nice -n 5 .venv/bin/python -I scripts/build_i2v_tables.py $SHM/exptower/id $SHM/exptower_tables "$d" > "runs/cold_ttab_$(basename "$d").log" 2>&1 &
done
wait
[ "$(ls $SHM/exptower_tables/*_i2v.npz 2>/dev/null | wc -l)" = 10 ] || { log "FAILED: tower tables"; exit 1; }
log "tables ready: tower val $(grep -o 'candidates with a vector [0-9.]*' runs/cold_ttab_val.log); pseudo $(grep -o 'candidates with a pseudo-audience [0-9.]*' runs/cold_pseudoaud.log | tail -1)"
# 2. the four students
BD=$(echo "$BASE" | sed -n 's/.*--i2v-dir \([^ ]*\).*/\1/p'); NB=$(echo "$BD" | tr ',' '\n' | wc -l)
V00="--i2v-dir $BD"
V10="--i2v-dir $BD,$SHM/exptower_tables --i2v-flags $((NB + 1)) --xfeat-dir $SHM/exptower_oof"
V01="--i2v-dir $BD,$SHM/pseudoaud --i2v-flags $((NB + 1)) --i2v-loo $NB --i2v-fill 0:$NB:64 --i2v-cos 64:192"
V11="--i2v-dir $BD,$SHM/pseudoaud,$SHM/exptower_tables --i2v-flags $((NB + 2)) --i2v-loo $NB --i2v-fill 0:$NB:64 --i2v-cos 64:192 --xfeat-dir $SHM/exptower_oof"
TRAIN=$(ls -d data/compact/train_*_* | tr '\n' ' ')
ALL=$(for d in $TRAIN; do printf -- "--train %s " "$d"; done)
K="--amp fp16 --ema 0.999 --distill runs/teacher16 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 12 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states"
COMMON="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --hist-mask 0.15 --mask-aux 1.0"
EBP=""; grep -q "^verdict: supported" runs/t16_end_by_page_readout.txt 2>/dev/null && EBP="--end-by-page"
run() {  # run <gpu> <out> <views...>
  gpu=$1; out=$2; shift 2
  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -I scripts/train_nn.py $ALL $K "$@" --cross-layers 4 --hist-layers 3 --d 192 $COMMON $EBP --seed 1601 --out "runs/$out" > "runs/$out.log" 2>&1
}
KS="${K/--eval-every 8000/--eval-every 300}"
rm -rf runs/smoke-cold
CUDA_VISIBLE_DEVICES=0 timeout 1800 .venv/bin/python -I scripts/train_nn.py --train data/compact/train_000_063 $KS $V11 --max-minutes 3 --cross-layers 4 --hist-layers 3 --d 192 $COMMON $EBP --seed 1 --out runs/smoke-cold > runs/smoke-cold.log 2>&1 \
  || { log "STOP: CUDA smoke of the full arm failed (runs/smoke-cold.log)"; exit 1; }
rm -rf runs/smoke-cold
log "smoke OK; starting nn-211..214"
[ -e runs/nn-211 ] || run 0 nn-211 $V00 &
sleep 60; [ -e runs/nn-212 ] || run 1 nn-212 $V10 &
sleep 60; [ -e runs/nn-213 ] || run 0 nn-213 $V01 &
sleep 60; [ -e runs/nn-214 ] || run 1 nn-214 $V11 &
wait
R=runs/proposals/r25_pair_readout.py
.venv/bin/python -I $R data/compact/val --name tower --pair runs/nn-211/val_scores_snap.npy,runs/nn-212/val_scores_snap.npy --pair runs/nn-213/val_scores_snap.npy,runs/nn-214/val_scores_snap.npy > runs/cold_tower_readout.txt 2>&1
.venv/bin/python -I $R data/compact/val --name fill --pair runs/nn-211/val_scores_snap.npy,runs/nn-213/val_scores_snap.npy --pair runs/nn-212/val_scores_snap.npy,runs/nn-214/val_scores_snap.npy > runs/cold_fill_readout.txt 2>&1
log "tower read-out: $(grep -o '^verdict: .*' runs/cold_tower_readout.txt | tail -1)"
log "fill read-out: $(grep -o '^verdict: .*' runs/cold_fill_readout.txt | tail -1)"
log DONE
