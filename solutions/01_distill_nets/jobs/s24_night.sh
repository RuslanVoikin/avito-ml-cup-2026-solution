#!/bin/bash
# NIGHT family 11-15/16 — DRAFT (written 11-15 ~08:00 UTC, BEFORE any COLD3 val / read-out was seen).
# Launch ONLY with a separate decision and after a top-up (≈ 8.5 h × $1.20 ≈ $10.2 of box time).
#
# Pre-registered rules (fixed now, applied automatically when COLD3 is done):
#   * cos head (--i2v-cos 64:192) in every arm (CU: supported, log-rank t +2.24);
#   * nbrx ON iff runs/cold3_nbrx_readout.txt ends with "verdict: supported" (r25: log-rank t >= 2 and NDCG >= 0), else OFF;
#   * usercond OFF (CU: no evidence; whatever COLD3 says, it is not added mid-stream);
#   * MODE=f5stop (CHOSEN 11-15 ~09:30 UTC): 2 x 2 test-faithful f5-dynamics INPUTS x --stop-aux 0.3, seed 1901:
#     nn-251 base, 252 +f5 (--xfeat-dir F5DIR [+ nbrx columns] --xfeat-host), 253 +stop-aux, 254 +f5 +stop-aux; one f5 arm per GPU.
#     F5DIR = scripts/build_f5dyn.py v2 --randp (pool = randomized train feeds at test density in 4-day blocks: later / earlier
#     appearance share 0.179-0.181 on randomized train rows = test 0.180; every column matches test). Waits for COLD3 AND for
#     runs/GO_NIGHT (jobs/local/go_night_when_funded.sh, credit >= $15) until WAIT_UNTIL. Read-outs: runs/night_f5_readout.txt
#     (raw students), runs/night_stopaux_readout.txt; the decisive f5 read-out is local: raw f5 student vs base + the post-hoc f5
#     rule (pre-registered: primary = f5 student WITHOUT the rule vs base WITH it, r25 log-rank, 2 pairs).
#   * MODE=factorial (previous recommendation): 2 x 2 --i2v-hcos x --stop-aux 0.3 on one seed (1901): nn-251 base,
#     252 +hcos, 253 +stop-aux, 254 +both -> runs/night_hcos_readout.txt and runs/night_stopaux_readout.txt (2 pairs each);
#     stop-aux = new LABELS (the last displayed item of a train feed, when not a contact, ranked first on the nuisance-free
#     relevance logits; round 15, INSCAFER), never run on the GPU before (its v4 family was replaced on 11-14);
#   * MODE=hcos: two seed pairs, base vs base + --i2v-hcos 0:64,64:192 (explicit cos of the candidate with the
#     user's HISTORY inside the item2vec and the audience part of the multi table: max / mean / max over the first 10 events /
#     decayed max, 8 numeric inputs) -> hcos read-out (r25 + pair_pc_split), runs/night_hcos_readout.txt;
#     MODE=seeds: four base students on new seeds, no factor (the user's plan for "nbrx supported").
#   nn-251 base s1, nn-252 base+hcos s1, nn-253 base s2, nn-254 base+hcos s2 (MODE=seeds: nn-251..254 = base on s1..s4).
# Recipe identical to COLD3 (teacher16, KD w2 softmax, 12 ep, --fast, end-bias, snap evals 6 / 12, d192 4+3, multi clean tables).
# Code needed on the box for MODE=hcos: src/avito/nn.py + scripts/train_nn.py + scripts/rescore_nn.py with --i2v-hcos
# (local smoke: runs/proposals/smoke_i2v_hcos.py + CLI run; box CPU check on real val: runs/hcos_check/check.out).
# Waits for COLD3 to finish (marker "COLD3 DONE" / "COLD3 STOP" / "COLD3 FAILED", or no jobs/s23_cold_v3.sh left) up to
# WAIT_UNTIL; reuses /dev/shm/cold/nbrx when present (rebuild ≈ 40 min after a box restart). Markers "NIGHT ...".
#   MODE=f5stop setsid nohup bash jobs/s24_night.sh > runs/s24_night.out 2>&1 < /dev/null &
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
MODE=${MODE:?MODE=f5stop, MODE=factorial, MODE=hcos or MODE=seeds}
log() { echo "NIGHT $*" >> runs/s19_markers.log; }
[ "$MODE" = f5stop ] || [ "$MODE" = factorial ] || [ "$MODE" = hcos ] || [ "$MODE" = seeds ] || { log "STOP: unknown MODE $MODE"; exit 1; }
F5DIR=${F5DIR:-/workspace/avito/xfeat_f5r}
if [ "$MODE" = f5stop ] && { ! grep -q "xfeat-host" scripts/train_nn.py || [ "$(ls $F5DIR/*_x.npy 2>/dev/null | wc -l)" != 10 ]; }; then
  log "STOP: MODE=f5stop needs train_nn.py with --xfeat-host and the 10 test-faithful f5 files in $F5DIR"; exit 1
fi
if [ "$MODE" != seeds ] && ! { grep -q "i2v_hcos" src/avito/nn.py && grep -q "i2v-hcos" scripts/train_nn.py && grep -q "i2v_hcos" scripts/rescore_nn.py; }; then
  log "STOP: MODE=$MODE but the code on the box has no --i2v-hcos (push src/avito/nn.py, scripts/train_nn.py, scripts/rescore_nn.py)"; exit 1
fi
WAIT_UNTIL=$(date -d "${WAIT_UNTIL:-2026-11-15 18:30 UTC}" +%s)
log "armed (mode $MODE); waiting for COLD3"
until grep -qE "^COLD3 (DONE|STOP|FAILED)" runs/s19_markers.log || ! pgrep -f "[j]obs/s23_cold_v3.sh" > /dev/null; do
  [ "$(date +%s)" -ge "$WAIT_UNTIL" ] && { log "STOP: COLD3 still running at WAIT_UNTIL"; exit 1; }
  sleep 60
done
log "COLD3 over; waiting for runs/GO_NIGHT (created by jobs/local/go_night_when_funded.sh when the credit is enough)"
until [ -f runs/GO_NIGHT ] || [ "${SKIP_GO:-0}" = 1 ]; do
  [ "$(date +%s)" -ge "$WAIT_UNTIL" ] && { log "STOP: no GO_NIGHT by WAIT_UNTIL (not funded)"; exit 1; }
  sleep 60
done
log "GO: $(cat runs/GO_NIGHT 2>/dev/null)"
sleep 30
pgrep -f "[s]cripts/train_nn.py" > /dev/null && { log "STOP: a train_nn.py is still running after COLD3"; exit 1; }
BASE=${BASE:-"--i2v-dir runs/multi_clean_tables"}
COS="--i2v-cos 64:192"
HC="--i2v-hcos 0:64,64:192"
SHM=/dev/shm/cold
NBRX=off; grep -q "^verdict: supported" runs/cold3_nbrx_readout.txt 2>/dev/null && NBRX=on
XF=""
if [ "$NBRX" = on ]; then
  SPLITS=$(ls -d data/compact/train_*_* | tr '\n' ' ')" data/compact/val data/compact/test"
  if [ "$(ls $SHM/nbrx/*_x.npy 2>/dev/null | wc -l)" != 10 ]; then  # /dev/shm is wiped by a box restart: rebuild as COLD3 did
    mkdir -p $SHM
    SPL=$(for d in $SPLITS; do printf -- "--split %s " "$d"; done)
    [ "$(ls $SHM/pseudoaud/*_i2v.npz 2>/dev/null | wc -l)" = 10 ] || CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/build_pseudo_audience.py \
        --multi runs/multi_clean_tables --out $SHM/pseudoaud $SPL --device cuda --knn 10 --lam 20 --numerator --group-feeds 20000 > runs/night_pseudoaud.log 2>&1
    [ "$(ls $SHM/pseudoaud/*_i2v.npz 2>/dev/null | wc -l)" = 10 ] || { log "FAILED: pseudo-audience tables (runs/night_pseudoaud.log)"; exit 1; }
    nice -n 5 .venv/bin/python -I scripts/build_nbr_xfeat.py $SHM/pseudoaud $SHM/nbrx $SPLITS > runs/night_nbrx.log 2>&1 \
      || { log "FAILED: nbr features (runs/night_nbrx.log)"; exit 1; }
  fi
  XF="--xfeat-dir $SHM/nbrx"
fi
V0="$BASE $COS $XF"
V1="$V0 $HC"
V0F=""
if [ "$MODE" = f5stop ]; then  # f5 arm: test-faithful f5 dynamics (9 columns) appended to the base's xfeat (nbrx 2 columns if on)
  XC=$F5DIR
  if [ "$NBRX" = on ]; then
    XC=/dev/shm/night_xf; mkdir -p $XC
    for d in $(ls -d data/compact/train_*_*) data/compact/val data/compact/test; do
      s=$(basename $d)
      [ -f $XC/${s}_x.npy ] || .venv/bin/python -I -c "import numpy as np; a = np.load('$SHM/nbrx/${s}_x.npy'); b = np.load('$F5DIR/${s}_x.npy'); assert len(a) == len(b), ('$s', len(a), len(b)); np.save('$XC/${s}_x.npy', np.concatenate([a.astype(np.float16), b.astype(np.float16)], 1))" \
        || { log "FAILED: combined xfeat for $s"; exit 1; }
    done
  fi
  V0F="$BASE $COS --xfeat-dir $XC --xfeat-host"
fi
log "start (mode $MODE; nbrx $NBRX; base: $V0; disk $(df -BG --output=avail /workspace | tail -1 | tr -dc '0-9') GB)"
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
SA="--stop-aux 0.3"
SMOKE="$V0"; [ "$MODE" = hcos ] && SMOKE="$V1"; [ "$MODE" = factorial ] && SMOKE="$V1 $SA"; [ "$MODE" = f5stop ] && SMOKE="$V0F $SA"
rm -rf runs/smoke-night
CUDA_VISIBLE_DEVICES=0 timeout 1800 .venv/bin/python -I scripts/train_nn.py --train data/compact/train_000_063 $KS $SMOKE --max-minutes 3 --cross-layers 4 --hist-layers 3 --d 192 $COMMON $EBP --seed 1 --out runs/smoke-night > runs/smoke-night.log 2>&1 \
  || { log "STOP: CUDA smoke of the full arm failed (runs/smoke-night.log)"; exit 1; }
rm -rf runs/smoke-night
R=runs/proposals/r25_pair_readout.py; P=runs/proposals/pair_pc_split.py
if [ "$MODE" = f5stop ]; then
  log "smoke OK; starting the 2 x 2 f5-dynamics inputs x stop-aux (seed 1901): nn-251 base, nn-252 +f5, nn-253 +stop-aux, nn-254 +f5 +stop-aux"
  [ -e runs/nn-251 ] || run 0 nn-251 1901 $V0 &
  sleep 60; [ -e runs/nn-252 ] || run 1 nn-252 1901 $V0F &
  sleep 60; [ -e runs/nn-253 ] || run 1 nn-253 1901 $V0 $SA &
  sleep 60; [ -e runs/nn-254 ] || run 0 nn-254 1901 $V0F $SA &
  wait
  FP="--pair runs/nn-251/val_scores_snap.npy,runs/nn-252/val_scores_snap.npy --pair runs/nn-253/val_scores_snap.npy,runs/nn-254/val_scores_snap.npy"
  SP="--pair runs/nn-251/val_scores_snap.npy,runs/nn-253/val_scores_snap.npy --pair runs/nn-252/val_scores_snap.npy,runs/nn-254/val_scores_snap.npy"
  .venv/bin/python -I $R data/compact/val --name f5-raw $FP > runs/night_f5_readout.txt 2>&1
  .venv/bin/python -I $P --name f5-raw $FP >> runs/night_f5_readout.txt 2>&1
  .venv/bin/python -I $R data/compact/val --name stop-aux $SP > runs/night_stopaux_readout.txt 2>&1
  .venv/bin/python -I $P --name stop-aux $SP >> runs/night_stopaux_readout.txt 2>&1
  log "f5 read-out (raw students; the decisive one vs base + post-hoc rule is local): $(grep -o '^verdict: .*' runs/night_f5_readout.txt | tail -1)"
  log "stop-aux read-out: $(grep -o '^verdict: .*' runs/night_stopaux_readout.txt | tail -1)"
elif [ "$MODE" = factorial ]; then
  log "smoke OK; starting the 2 x 2 hcos x stop-aux (seed 1901): nn-251 base, nn-252 +hcos, nn-253 +stop-aux, nn-254 +hcos +stop-aux"
  [ -e runs/nn-251 ] || run 0 nn-251 1901 $V0 &
  sleep 60; [ -e runs/nn-252 ] || run 1 nn-252 1901 $V1 &
  sleep 60; [ -e runs/nn-253 ] || run 0 nn-253 1901 $V0 $SA &
  sleep 60; [ -e runs/nn-254 ] || run 1 nn-254 1901 $V1 $SA &
  wait
  HP="--pair runs/nn-251/val_scores_snap.npy,runs/nn-252/val_scores_snap.npy --pair runs/nn-253/val_scores_snap.npy,runs/nn-254/val_scores_snap.npy"
  SP="--pair runs/nn-251/val_scores_snap.npy,runs/nn-253/val_scores_snap.npy --pair runs/nn-252/val_scores_snap.npy,runs/nn-254/val_scores_snap.npy"
  .venv/bin/python -I $R data/compact/val --name hcos $HP > runs/night_hcos_readout.txt 2>&1
  .venv/bin/python -I $P --name hcos $HP >> runs/night_hcos_readout.txt 2>&1
  .venv/bin/python -I $R data/compact/val --name stop-aux $SP > runs/night_stopaux_readout.txt 2>&1
  .venv/bin/python -I $P --name stop-aux $SP >> runs/night_stopaux_readout.txt 2>&1
  log "hcos read-out: $(grep -o '^verdict: .*' runs/night_hcos_readout.txt | tail -1)"
  log "stop-aux read-out: $(grep -o '^verdict: .*' runs/night_stopaux_readout.txt | tail -1)"
elif [ "$MODE" = hcos ]; then
  log "smoke OK; starting nn-251 (base s1901), nn-252 (+hcos s1901), nn-253 (base s1902), nn-254 (+hcos s1902)"
  [ -e runs/nn-251 ] || run 0 nn-251 1901 $V0 &
  sleep 60; [ -e runs/nn-252 ] || run 1 nn-252 1901 $V1 &
  sleep 60; [ -e runs/nn-253 ] || run 0 nn-253 1902 $V0 &
  sleep 60; [ -e runs/nn-254 ] || run 1 nn-254 1902 $V1 &
  wait
  HP="--pair runs/nn-251/val_scores_snap.npy,runs/nn-252/val_scores_snap.npy --pair runs/nn-253/val_scores_snap.npy,runs/nn-254/val_scores_snap.npy"
  .venv/bin/python -I $R data/compact/val --name hcos $HP > runs/night_hcos_readout.txt 2>&1
  .venv/bin/python -I $P --name hcos $HP >> runs/night_hcos_readout.txt 2>&1
  log "hcos read-out: $(grep -o '^verdict: .*' runs/night_hcos_readout.txt | tail -1); pc axis: $(grep -A1 '^pooled' runs/night_hcos_readout.txt | tail -1 | tr -s ' ')"
else
  log "smoke OK; starting nn-251..254 (base, seeds 1901..1904)"
  [ -e runs/nn-251 ] || run 0 nn-251 1901 $V0 &
  sleep 60; [ -e runs/nn-252 ] || run 1 nn-252 1902 $V0 &
  sleep 60; [ -e runs/nn-253 ] || run 0 nn-253 1903 $V0 &
  sleep 60; [ -e runs/nn-254 ] || run 1 nn-254 1904 $V0 &
  wait
fi
for r in nn-251 nn-252 nn-253 nn-254; do
  log "$r snapshot: $(python3 -I -c "import json; j = json.load(open('runs/$r/run.json')); print(round(j.get('snap_val', 0), 5), 'a', round(j.get('snap_val_a', 0), 5), 'b', round(j.get('snap_val_b', 0), 5))" 2>/dev/null || echo missing)"
done
log DONE
