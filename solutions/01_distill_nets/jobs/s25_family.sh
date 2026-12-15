#!/bin/bash
# Night 16/17 family — DRAFT (written 2026-11-15 ~10:20 UTC). Launch only after the morning
# read-outs of jobs/s24_night.sh (f5 × stop-aux) and COLD3 (nbrx). The base is set by env flags decided from those verdicts:
#   F5=1    test-faithful f5 / item-dynamics inputs (/workspace/avito/xfeat_f5r, 15 columns, --xfeat-host)
#   STOP=1  --stop-aux 0.3
#   NBRX=1  nbrx columns (/dev/shm/cold/nbrx, rebuilt as in s24_night.sh if /dev/shm was wiped)
# Always: multi clean tables + cos head, teacher16, KD w2, 12 epochs, d192 4+3, snap evals 6 / 12 (the COLD3 / night recipe).
#   MODE=max        four students of the base on seeds 2001..2004 (nn-261..264) — the new blend core;
#   MODE=amhc       (DEFAULT proposal): 2 × 2 train-only vector MASKS × --i2v-hcos 0:64,64:192, seed 2001: nn-261 base,
#                   262 +hcos, 263 +masks, 264 +both → runs/s25_hcos_readout.txt, runs/s25_masks_readout.txt. MASKS=hist (default):
#                   --i2v-hist-mask 0.657,0.688,0.757,0.842,0.918,1.0 (history vectors kept per position bin, newest tokens 0.79
#                   train vs 0.52 test); MASKS=both adds --i2v-age-mask 0.009,0.025,0.50,0.88 (candidate vectors by listing age);
#                   MASKS=age = the candidate mask alone. The candidate mask is NOT the default (11-15 ~11:50 UTC): EXPERIMENTS 11-14
#                   "coverage-matched training mask — NOT recommended" (young train items would look better than old ones; young
#                   cold rows convert worse on val) and the main line's val calibration (young no-vector rows already
#                   realised / expected 0.96, nothing to fix) → bundled, a harmful candidate mask could hide a useful history mask;
#   MODE=masks      2 × 2 --i2v-age-mask × --i2v-hist-mask (each mask read on its own), seed 2001: nn-261 base, 262 +history mask,
#                   263 +age mask, 264 +both → runs/s25_histmask_readout.txt, runs/s25_agemask_readout.txt;
#                   amhc / masks need nn.py 7ab86203 / train_nn.py f9392be3 on the box (jobs/local/push_s25_1116.sh);
#   MODE=teacher    (needs F5=1) 2 seeds × {teacher16, teacher18 = teacher16 + the hand f5 rule on train rows from the
#                   test-faithful inputs, scripts/build_teacher_f5.py}: nn-261 t16 s2001, 262 t18 s2001, 263 t16 s2002, 264 t18 s2002
#                   → runs/s25_teacher_readout.txt; all four are f5 students for the blend either way;
#   MODE=factorial  2 × 2 --i2v-hcos 0:64,64:192 × domain flag (runs/randp/<split>_x.npy) on the base, seed 2001:
#                   nn-261 base, 262 +hcos, 263 +flag, 264 +both → runs/s25_hcos_readout.txt, runs/s25_flag_readout.txt.
# Markers "S25 ...". One xfeat dir per arm is assembled in /dev/shm/s25_xf_<tag> (column order: nbrx, f5, flag).
#   F5=1 STOP=1 NBRX=0 MODE=max setsid nohup bash jobs/s25_family.sh > runs/s25_family.out 2>&1 < /dev/null &
#   (optional T18=1 with F5=1: every arm distills from runs/teacher18 instead of teacher16)
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
MODE=${MODE:?MODE=amhc, MODE=masks, MODE=max, MODE=teacher or MODE=factorial}; MASKS=${MASKS:-hist}; F5=${F5:?0/1}; STOP=${STOP:?0/1}; NBRX=${NBRX:?0/1}
log() { echo "S25 $*" >> runs/s19_markers.log; }
{ [ "$MODE" = amhc ] || [ "$MODE" = masks ]; } && ! grep -q "i2v-hist-mask" scripts/train_nn.py && { log "STOP: MODE=$MODE needs train_nn.py with --i2v-age-mask / --i2v-hist-mask"; exit 1; }
case "$MASKS" in hist|age|both) ;; *) log "STOP: MASKS must be hist, age or both"; exit 1;; esac
[ "$MODE" = teacher ] && { [ "$F5" = 1 ] && [ "$(ls runs/teacher18/*_scores.npy 2>/dev/null | wc -l)" = 8 ] || { log "STOP: MODE=teacher needs F5=1 and runs/teacher18"; exit 1; }; }
pgrep -f "[s]cripts/train_nn.py" > /dev/null && { log "STOP: a train_nn.py is running"; exit 1; }
SPLITS="$(ls -d data/compact/train_*_* | tr '\n' ' ') data/compact/val data/compact/test"
SHM=/dev/shm/cold
if [ "$NBRX" = 1 ] && [ "$(ls $SHM/nbrx/*_x.npy 2>/dev/null | wc -l)" != 10 ]; then
  mkdir -p $SHM; SPL=$(for d in $SPLITS; do printf -- "--split %s " "$d"; done)
  [ "$(ls $SHM/pseudoaud/*_i2v.npz 2>/dev/null | wc -l)" = 10 ] || CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/build_pseudo_audience.py \
      --multi runs/multi_clean_tables --out $SHM/pseudoaud $SPL --device cuda --knn 10 --lam 20 --numerator --group-feeds 20000 > runs/s25_pseudoaud.log 2>&1
  nice -n 5 .venv/bin/python -I scripts/build_nbr_xfeat.py $SHM/pseudoaud $SHM/nbrx $SPLITS > runs/s25_nbrx.log 2>&1 || { log "FAILED: nbr features"; exit 1; }
fi
xdir() {  # xdir <tag> <with_flag 0/1> -> prints an --xfeat-dir argument (or nothing) for the base [+ flag]
  local tag=$1 flag=$2 parts=() d
  [ "$NBRX" = 1 ] && parts+=("$SHM/nbrx"); [ "$F5" = 1 ] && parts+=(/workspace/avito/xfeat_f5r); [ "$flag" = 1 ] && parts+=(runs/randp)
  [ ${#parts[@]} = 0 ] && return
  if [ ${#parts[@]} = 1 ]; then d=${parts[0]}; else
    d=/dev/shm/s25_xf_$tag; mkdir -p $d
    for s in $SPLITS; do s=$(basename $s); [ -f $d/${s}_x.npy ] || .venv/bin/python -I -c "import numpy as np, sys; np.save('$d/${s}_x.npy', np.concatenate([np.load(f'{p}/${s}_x.npy').astype(np.float16).reshape(-1, 1) if np.load(f'{p}/${s}_x.npy', mmap_mode='r').ndim == 1 else np.load(f'{p}/${s}_x.npy').astype(np.float16) for p in sys.argv[1:]], 1))" "${parts[@]}" || { log "FAILED xfeat $tag $s"; exit 1; }; done
  fi
  echo "--xfeat-dir $d --xfeat-host"
}
BASE="--i2v-dir runs/multi_clean_tables --i2v-cos 64:192"
SA=""; [ "$STOP" = 1 ] && SA="--stop-aux 0.3"
HC="--i2v-hcos 0:64,64:192"
AGEM="--i2v-age-mask 0.009,0.025,0.50,0.88"; HISTM="--i2v-hist-mask 0.657,0.688,0.757,0.842,0.918,1.0"
case "$MASKS" in hist) AM="$HISTM";; age) AM="$AGEM";; both) AM="$AGEM $HISTM";; esac
TRAIN=$(ls -d data/compact/train_*_* | tr '\n' ' '); ALL=$(for d in $TRAIN; do printf -- "--train %s " "$d"; done)
K="--amp fp16 --ema 0.999 --distill runs/teacher16 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 12 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states"
COMMON="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --hist-mask 0.15 --mask-aux 1.0"
K18="${K/runs\/teacher16/runs\/teacher18}"
# T18=1 (option, 11-15): all arms distill from teacher18 = teacher16 + the hand f5 rule on train rows — for an F5=1 base, so the
# f5-input students are not pulled back by an f5-blind teacher (KD weight 2 vs labels 1). Not a factor: every arm gets it.
T18=${T18:-0}
if [ "$T18" = 1 ]; then
  { [ "$F5" = 1 ] && [ "$MODE" != teacher ] && [ "$(ls runs/teacher18/*_scores.npy 2>/dev/null | wc -l)" = 8 ]; } \
    || { log "STOP: T18=1 needs F5=1, a mode other than teacher and runs/teacher18"; exit 1; }
  KUSE="$K18"
fi
run() { gpu=$1; out=$2; seed=$3; shift 3
  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -I scripts/train_nn.py $ALL ${KUSE:-$K} "$@" --cross-layers 4 --hist-layers 3 --d 192 $COMMON --seed "$seed" --out "runs/$out" > "runs/$out.log" 2>&1; }
X0=$(xdir base 0); X1=$(xdir flag 1)
V0="$BASE $X0 $SA"; VH="$V0 $HC"; VF="$BASE $X1 $SA"; VHF="$VF $HC"
log "start (mode $MODE; F5 $F5 STOP $STOP NBRX $NBRX T18 $T18$([ "$MODE" = amhc ] && echo " MASKS $MASKS"); base: $V0)"
KB="${KUSE:-$K}"; KS="${KB/--eval-every 8000/--eval-every 300}"; SMOKE="$VHF"; [ "$MODE" = max ] && SMOKE="$V0"; [ "$MODE" = amhc ] && SMOKE="$VH $AM"; [ "$MODE" = masks ] && SMOKE="$V0 $AGEM $HISTM"
rm -rf runs/smoke-s25
CUDA_VISIBLE_DEVICES=0 timeout 1800 .venv/bin/python -I scripts/train_nn.py --train data/compact/train_000_063 $KS $SMOKE --max-minutes 3 --cross-layers 4 --hist-layers 3 --d 192 $COMMON --seed 1 --out runs/smoke-s25 > runs/smoke-s25.log 2>&1 \
  || { log "STOP: CUDA smoke failed (runs/smoke-s25.log)"; exit 1; }
rm -rf runs/smoke-s25
R=runs/proposals/r25_pair_readout.py; P=runs/proposals/pair_pc_split.py
if [ "$MODE" = amhc ]; then
  log "smoke OK; starting the 2 x 2 masks ($MASKS) x hcos (seed 2001): nn-261 base, 262 +hcos, 263 +masks, 264 +both"
  [ -e runs/nn-261 ] || run 0 nn-261 2001 $V0 &
  sleep 60; [ -e runs/nn-262 ] || run 1 nn-262 2001 $VH &
  sleep 60; [ -e runs/nn-263 ] || run 1 nn-263 2001 $V0 $AM &
  sleep 60; [ -e runs/nn-264 ] || run 0 nn-264 2001 $VH $AM &
  wait
  HP="--pair runs/nn-261/val_scores_snap.npy,runs/nn-262/val_scores_snap.npy --pair runs/nn-263/val_scores_snap.npy,runs/nn-264/val_scores_snap.npy"
  AP="--pair runs/nn-261/val_scores_snap.npy,runs/nn-263/val_scores_snap.npy --pair runs/nn-262/val_scores_snap.npy,runs/nn-264/val_scores_snap.npy"
  .venv/bin/python -I $R data/compact/val --name hcos $HP > runs/s25_hcos_readout.txt 2>&1; .venv/bin/python -I $P --name hcos $HP >> runs/s25_hcos_readout.txt 2>&1
  .venv/bin/python -I $R data/compact/val --name "masks-$MASKS" $AP > runs/s25_masks_readout.txt 2>&1; .venv/bin/python -I $P --name "masks-$MASKS" $AP >> runs/s25_masks_readout.txt 2>&1
  log "hcos read-out: $(grep -o '^verdict: .*' runs/s25_hcos_readout.txt | tail -1)"; log "masks ($MASKS) read-out: $(grep -o '^verdict: .*' runs/s25_masks_readout.txt | tail -1)"
elif [ "$MODE" = masks ]; then
  log "smoke OK; starting the 2 x 2 age mask x history mask (seed 2001): nn-261 base, 262 +history mask, 263 +age mask, 264 +both"
  [ -e runs/nn-261 ] || run 0 nn-261 2001 $V0 &
  sleep 60; [ -e runs/nn-262 ] || run 1 nn-262 2001 $V0 $HISTM &
  sleep 60; [ -e runs/nn-263 ] || run 1 nn-263 2001 $V0 $AGEM &
  sleep 60; [ -e runs/nn-264 ] || run 0 nn-264 2001 $V0 $AGEM $HISTM &
  wait
  HP="--pair runs/nn-261/val_scores_snap.npy,runs/nn-262/val_scores_snap.npy --pair runs/nn-263/val_scores_snap.npy,runs/nn-264/val_scores_snap.npy"
  AP="--pair runs/nn-261/val_scores_snap.npy,runs/nn-263/val_scores_snap.npy --pair runs/nn-262/val_scores_snap.npy,runs/nn-264/val_scores_snap.npy"
  .venv/bin/python -I $R data/compact/val --name hist-mask $HP > runs/s25_histmask_readout.txt 2>&1; .venv/bin/python -I $P --name hist-mask $HP >> runs/s25_histmask_readout.txt 2>&1
  .venv/bin/python -I $R data/compact/val --name age-mask $AP > runs/s25_agemask_readout.txt 2>&1; .venv/bin/python -I $P --name age-mask $AP >> runs/s25_agemask_readout.txt 2>&1
  log "history-mask read-out: $(grep -o '^verdict: .*' runs/s25_histmask_readout.txt | tail -1)"; log "age-mask read-out: $(grep -o '^verdict: .*' runs/s25_agemask_readout.txt | tail -1)"
elif [ "$MODE" = teacher ]; then
  log "smoke OK; starting the teacher pairs (f5 base): nn-261 t16 s2001, nn-262 t18 s2001, nn-263 t16 s2002, nn-264 t18 s2002"
  [ -e runs/nn-261 ] || run 0 nn-261 2001 $V0 &
  sleep 60; [ -e runs/nn-262 ] || KUSE="$K18" run 1 nn-262 2001 $V0 &
  sleep 60; [ -e runs/nn-263 ] || run 0 nn-263 2002 $V0 &
  sleep 60; [ -e runs/nn-264 ] || KUSE="$K18" run 1 nn-264 2002 $V0 &
  wait
  TP="--pair runs/nn-261/val_scores_snap.npy,runs/nn-262/val_scores_snap.npy --pair runs/nn-263/val_scores_snap.npy,runs/nn-264/val_scores_snap.npy"
  .venv/bin/python -I $R data/compact/val --name teacher18 $TP > runs/s25_teacher_readout.txt 2>&1; .venv/bin/python -I $P --name teacher18 $TP >> runs/s25_teacher_readout.txt 2>&1
  log "teacher18 read-out: $(grep -o '^verdict: .*' runs/s25_teacher_readout.txt | tail -1)"
elif [ "$MODE" = max ]; then
  log "smoke OK; starting nn-261..264 (base, seeds 2001..2004)"
  [ -e runs/nn-261 ] || run 0 nn-261 2001 $V0 &
  sleep 60; [ -e runs/nn-262 ] || run 1 nn-262 2002 $V0 &
  sleep 60; [ -e runs/nn-263 ] || run 0 nn-263 2003 $V0 &
  sleep 60; [ -e runs/nn-264 ] || run 1 nn-264 2004 $V0 &
  wait
else
  log "smoke OK; starting the 2 x 2 hcos x domain flag (seed 2001): nn-261 base, 262 +hcos, 263 +flag, 264 +both"
  [ -e runs/nn-261 ] || run 0 nn-261 2001 $V0 &
  sleep 60; [ -e runs/nn-262 ] || run 1 nn-262 2001 $VH &
  sleep 60; [ -e runs/nn-263 ] || run 1 nn-263 2001 $VF &
  sleep 60; [ -e runs/nn-264 ] || run 0 nn-264 2001 $VHF &
  wait
  HP="--pair runs/nn-261/val_scores_snap.npy,runs/nn-262/val_scores_snap.npy --pair runs/nn-263/val_scores_snap.npy,runs/nn-264/val_scores_snap.npy"
  FP="--pair runs/nn-261/val_scores_snap.npy,runs/nn-263/val_scores_snap.npy --pair runs/nn-262/val_scores_snap.npy,runs/nn-264/val_scores_snap.npy"
  .venv/bin/python -I $R data/compact/val --name hcos $HP > runs/s25_hcos_readout.txt 2>&1; .venv/bin/python -I $P --name hcos $HP >> runs/s25_hcos_readout.txt 2>&1
  .venv/bin/python -I $R data/compact/val --name flag $FP > runs/s25_flag_readout.txt 2>&1; .venv/bin/python -I $P --name flag $FP >> runs/s25_flag_readout.txt 2>&1
  log "hcos read-out: $(grep -o '^verdict: .*' runs/s25_hcos_readout.txt | tail -1)"; log "flag read-out: $(grep -o '^verdict: .*' runs/s25_flag_readout.txt | tail -1)"
fi
for r in nn-261 nn-262 nn-263 nn-264; do
  log "$r snapshot: $(python3 -I -c "import json; j = json.load(open('runs/$r/run.json')); print(round(j.get('snap_val', 0), 5))" 2>/dev/null || echo missing)"
done
log DONE
