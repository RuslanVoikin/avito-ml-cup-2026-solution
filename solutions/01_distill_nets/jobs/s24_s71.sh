#!/bin/bash
# s71 (24.11 ~23:15 MSK; runs on the box as
# jobs/s24_s71.sh): val fine-tune (a teammate's idea 3; hivaze also has a fine-tuned branch) with a cross-validated read.
#  CV on the S31 polished members nn-703..706 (from their model.pt), trainer copy /workspace/agents/main/valft/train_nn_valft.py (VALFT_PART):
#    even -> read on the odd feeds  nn-1011..1014 | odd -> read on even  nn-1021..1024   (random halves; 25 users have 2 val feeds)
#    tue  -> read on Thursday      nn-1031..1034 | thu -> read on Tue   nn-1041..1044   (no user is on both days; tue -> thu = forward in time,
#                                                                                         the mechanism "fresher data for a later day"; thu -> tue = control)
#  Production: the 14 polished record members on ALL val (--mix-val-all 1): 701 702 703-706 715-718 671-674 -> nn-1101 1102 1103-1106 1115-1118 1171-1174
# Recipe: --polish (dropout 0, no history masking) --epochs 2 --lr 1e-4 --ema 0.99 --eval-every 16 --snap-evals 4; val feeds train labels-only (no
# nuisance / KD); --since 2026-09-21 drops every train feed (one train chunk is passed only because the trainer needs a --train path; --init
# restores the architecture from the source's run.json). Reads use *_snap.npy = mean of the last 4 evaluations, never selected on val.
# Chain: after s70's GPU work ("^S70 HH:MM free ... ready for pull (" or "^S70 DONE"); 4 runs at a time (2 per GPU); never next to other GPU jobs.
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "S71 $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
fin() { echo "S71 DONE" >> runs/s19_markers.log; }
freem() { df -BM --output=avail /workspace | tail -1 | tr -dc 0-9; }
PY=.venv/bin/python; VT=/workspace/agents/main/valft/train_nn_valft.py
END=$(( $(date +%s) + 30 * 3600 ))
log "armed (pid $$): val fine-tune CV (nn-1011..1044 from 703-706) + production (nn-1101..1174 from the 14 polished members); after s70's GPU work"
until grep -Eq "^S70 [0-9]{2}:[0-9]{2} free .*ready for pull \(|^S70 DONE" runs/s19_markers.log; do
  [ "$(date +%s)" -ge "$END" ] && { log "STOP: s70 never finished"; fin; exit 1; }; sleep 60; done
until ! pgrep -f "[s]cripts/(train|rescore)_nn.py|[t]rain_nn_hv.py|[t]rain_nn_valft.py|[s]core_rulermask|[h]v_run.py" > /dev/null; do sleep 30; done
log "GPUs free"
[ "$(md5sum < $VT | cut -c1-8)" = b1605e04 ] && [ "$(md5sum < src/avito/nn.py | cut -c1-8)" = 3dca47ad ] || { log "STOP: trainer copy / nn.py md5"; fin; exit 1; }
free=$(freem); [ "${free:-0}" -ge 2500 ] || { log "STOP: only ${free} MB free"; fin; exit 1; }
for i in 701 702 703 704 705 706 715 716 717 718 671 672 673 674; do [ -f runs/nn-$i/model.pt ] && [ -f runs/nn-$i/run.json ] || { log "STOP: runs/nn-$i missing"; fin; exit 1; }; done
FTB="--train data/compact/train_448_511 --amp fp16 --ema 0.99 --eval-every 16 --fast --end-bias --snap-evals 4 --epochs 2 --lr 1e-4 --polish --since 2026-09-21"
COMMON="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --mask-aux 1.0 --hist-mask 0.15 --cross-layers 4 --hist-layers 3 --d 192"
VN5N="--i2v-dir runs/multi_clean_tables --i2v-cos 64:192 --xfeat-dir /workspace/avito/xfeat_f5n --xfeat-host --stop-aux 0.3"
VN5R="--i2v-dir runs/multi_clean_tables --i2v-cos 64:192 --xfeat-dir /workspace/avito/xfeat_f5r --xfeat-host --stop-aux 0.3"
HD="--f5-head 64 --f5-head-in static"
flags_of() { case $1 in nn-701|nn-702) echo "$VN5R $HD" ;; nn-715|nn-716|nn-717|nn-718) echo "$VN5N" ;; *) echo "$VN5N $HD" ;; esac; }
seed_of() { $PY -I -c "import json; print(json.load(open('runs/$1/run.json'))['seed'])"; }
ftv() { local gpu=$1 out=$2 src=$3 part=$4 mode=$5
  [ -e runs/$out ] && { log "WARN: runs/$out exists, skipped"; return 0; }
  CUDA_VISIBLE_DEVICES=$gpu VALFT_PART=$part $PY -I $VT $FTB $COMMON $(flags_of $src) $mode --init runs/$src --seed "$(seed_of $src)" \
    --out runs/$out > runs/$out.log 2>&1; }
# job list: out src part mode
JOBS=()
for k in 3 4 5 6; do JOBS+=("nn-101$k nn-70$k even --mix-val-even:1" "nn-102$k nn-70$k odd --mix-val-even:1" "nn-103$k nn-70$k tue --mix-val-even:1" "nn-104$k nn-70$k thu --mix-val-even:1"); done
for p in "1101 701" "1102 702" "1103 703" "1104 704" "1105 705" "1106 706" "1115 715" "1116 716" "1117 717" "1118 718" "1171 671" "1172 672" "1173 673" "1174 674"; do
  set -- $p; JOBS+=("nn-$1 nn-$2 all --mix-val-all:1"); done
log "${#JOBS[@]} fine-tunes (16 CV + 14 production), 4 at a time"
i=0
while [ $i -lt ${#JOBS[@]} ]; do
  for slot in 0 1 2 3; do
    [ $((i + slot)) -lt ${#JOBS[@]} ] || break
    set -- ${JOBS[$((i + slot))]}; ftv $((slot / 2)) $1 $2 $3 "${4/:/ }" &
    sleep 20
  done; wait; i=$((i + 4))
done
CV=""; PROD=""
for j in "${JOBS[@]}"; do set -- $j; out=$1
  if [ -f runs/$out/val_scores_snap.npy ] && [ -f runs/$out/test_scores_snap.npy ]; then
    log "$out: $($PY -I -c "import json; j = json.load(open('runs/$out/run.json')); print('src', j.get('init'), 'part', j.get('valft_part'), 'all', j.get('mix_val_all'), 'snap_val', round(j.get('snap_val', 0), 5), 'seed', j.get('seed'))" 2>/dev/null)"
    if [ "$3" = all ]; then PROD="$PROD $out"; rm -f runs/$out/submission.parquet runs/$out/test_scores.npy runs/$out/test_scores_snaplong.npy
    else CV="$CV $out"; rm -f runs/$out/model.pt runs/$out/submission.parquet runs/$out/test_scores.npy runs/$out/test_scores_snap.npy runs/$out/test_scores_snaplong.npy; fi
  else log "WARN: $out did not finish ($(tail -1 runs/$out.log | cut -c1-140))"; fi
done
log "free $(freem) MB; ready for pull (cv:$CV ; prod:$PROD )"
t0=$(date +%s)
until [ -f runs/S71_PULLED ]; do [ $(( $(date +%s) - t0 )) -ge 3600 ] && { log "no S71_PULLED within 60 min -> release the box"; break; }; sleep 30; done
fin
