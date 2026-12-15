#!/bin/bash
# DRAFT v2 for 2026-11-15 (2026-11-14 evening, not launched): 2 x 2 "exposure tower view" x "neighbour-CF term as
# a student INPUT" (nbrx) on one control, teacher-16, seed 1601, two per GPU (~8.5 h). Replaces the fill arm of
# jobs/s21_cold_family.sh: the fill wrote pseudo-audiences into the audience slot (zero-training test: -0.05, within-cold AUC
# down) - nbrx instead gives the students the two scalars of the post-hoc term that works on val (+0.00038 over Brich,
# public-like +0.00075): [has, within-feed z over cold rows of cos(u, unit(P - u))], P = exposure sum + 20 x K-10 neighbour
# audience. Train chunks build P with --group-feeds 20000 (random groups of ~20K feeds, pool = the group's own items) so that
# train rows see test-like pools (density + own-history neighbours); val / test keep their split pools.
#   tower = BASE + runs/exptower_tables (ID residual vectors, own flag) + OOF tower score (--xfeat-dir)
#   nbrx  = BASE + --xfeat-dir with the 2 nbr columns (tower + nbrx: one concatenated xfeat dir)
# nn-211 (-, -), nn-212 (tower, -), nn-213 (-, nbrx), nn-214 (tower, nbrx). Read-outs (r25): tower = 211->212, 213->214;
# nbrx = 211->213, 212->214. Tables / features live in /dev/shm (rebuilt if the box stops).
# Needs PUSHED: nn.py / train_nn.py / rescore_nn.py (xfeat already supported), scripts/train_exposure_tower.py v3,
# scripts/build_pseudo_audience.py v4 (--group-feeds), scripts/build_nbr_xfeat.py. Markers "COLD ...".
# CAUTION: only BASE's --i2v-dir list is carried into V00..V11 (as in v1); if the exposure pair is supported and BASE gets
# its --i2v-flags / --i2v-cos, edit V00..V11 by hand (flags count = base views + tower view) before launching.
#   BASE="--i2v-dir runs/multi_clean_tables" setsid nohup bash jobs/s21_cold_family_v2.sh > runs/s21_cold_family_v2.out 2>&1 < /dev/null &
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
    --multi runs/multi_clean_tables --out $SHM/pseudoaud $SPL --device cuda --knn 10 --lam 20 --numerator --group-feeds 20000 > runs/cold_pseudoaud.log 2>&1 ) &
wait
[ -f $SHM/exptower/id/vectors.npy ] && [ "$(ls $SHM/exptower_oof/*_x.npy 2>/dev/null | wc -l)" = 10 ] || { log "FAILED: tower (runs/cold_tower.log)"; exit 1; }
[ "$(ls $SHM/pseudoaud/*_i2v.npz 2>/dev/null | wc -l)" = 10 ] || { log "FAILED: pseudo-audience tables (runs/cold_pseudoaud.log)"; exit 1; }
nice -n 5 .venv/bin/python -I scripts/build_nbr_xfeat.py $SHM/pseudoaud $SHM/nbrx $SPLITS > runs/cold_nbrx.log 2>&1 \
  || { log "FAILED: nbr features (runs/cold_nbrx.log)"; exit 1; }
.venv/bin/python -I - "$SHM" $SPLITS > runs/cold_xcat.log 2>&1 <<'PY' || { log "FAILED: concatenated xfeat dir"; exit 1; }
import sys
from pathlib import Path
import numpy as np
shm = sys.argv[1]; out = Path(f"{shm}/tower_nbrx"); out.mkdir(exist_ok=True)
for p in sys.argv[2:]:
    n = Path(p).name
    a = np.load(f"{shm}/exptower_oof/{n}_x.npy").astype(np.float32); b = np.load(f"{shm}/nbrx/{n}_x.npy").astype(np.float32)
    a = a[:, None] if a.ndim == 1 else a
    assert len(a) == len(b), (n, a.shape, b.shape)
    np.save(out / f"{n}_x.npy", np.concatenate([a, b], 1)); print(n, a.shape[1], "+", b.shape[1], flush=True)
PY
for d in $SPLITS; do
  nice -n 5 .venv/bin/python -I scripts/build_i2v_tables.py $SHM/exptower/id $SHM/exptower_tables "$d" > "runs/cold_ttab_$(basename "$d").log" 2>&1 &
done
wait
[ "$(ls $SHM/exptower_tables/*_i2v.npz 2>/dev/null | wc -l)" = 10 ] || { log "FAILED: tower tables"; exit 1; }
log "tables ready: tower val $(grep -o 'candidates with a vector [0-9.]*' runs/cold_ttab_val.log); nbrx val $(grep '^val:' runs/cold_nbrx.log)"
# 2. the four students
BD=$(echo "$BASE" | sed -n 's/.*--i2v-dir \([^ ]*\).*/\1/p'); NB=$(echo "$BD" | tr ',' '\n' | wc -l)
# every arm gets the explicit cos(user, real audience) input (--i2v-cos 64:192 of the first, multi view): post-hoc it adds
# +0.00025 over Brich+nbr (runs/blend-55, 11-14) -> it belongs to the control, the 2 x 2 then reads tower and nbrx on top of it
COS="--i2v-cos 64:192"
V00="--i2v-dir $BD $COS"
V10="--i2v-dir $BD,$SHM/exptower_tables --i2v-flags $((NB + 1)) --xfeat-dir $SHM/exptower_oof $COS"
V01="--i2v-dir $BD --xfeat-dir $SHM/nbrx $COS"
V11="--i2v-dir $BD,$SHM/exptower_tables --i2v-flags $((NB + 1)) --xfeat-dir $SHM/tower_nbrx $COS"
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
.venv/bin/python -I $R data/compact/val --name nbrx --pair runs/nn-211/val_scores_snap.npy,runs/nn-213/val_scores_snap.npy --pair runs/nn-212/val_scores_snap.npy,runs/nn-214/val_scores_snap.npy > runs/cold_nbrx_readout.txt 2>&1
log "tower read-out: $(grep -o '^verdict: .*' runs/cold_tower_readout.txt | tail -1)"
log "nbrx read-out: $(grep -o '^verdict: .*' runs/cold_nbrx_readout.txt | tail -1)"
log DONE
