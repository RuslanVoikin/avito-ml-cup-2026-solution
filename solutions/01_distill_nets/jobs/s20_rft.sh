#!/bin/bash
# Domain fine-tune test (2026-11-14, "find where we lose"): val / test are randomized feeds whose candidates are
# a wider draw than production feeds; train holds ~132.6K randomized feeds (runs/randp, P > 0.5, ~95 % pure). Fine-tune
# finished multi students on them (rft) vs on as many production feeds (pft, P <= 0.1, 5 % sample) — same init, teacher,
# steps, lr — so the read-out separates the DOMAIN effect from "a bit more training". Runs next to the twins (one twin per
# GPU leaves ~12 GB). Read-out: runs/proposals/r25_pair_readout.py, pairs pft -> rft for nn-184 and nn-192. Markers "RFT".
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "RFT $*" >> runs/s19_markers.log; }
log "armed (waits for the twins)"
until grep -q -E "^EXPAUD (nn-199 .* started|FAILED|STOP|not run)" runs/s19_markers.log; do sleep 60; done
grep -q "^EXPAUD nn-199 .* started" runs/s19_markers.log || { log "not run: no twins"; exit 0; }
sleep 900  # let the twins load their data first
TRAIN=$(ls -d data/compact/train_*_* | tr '\n' ' ')
ALL=$(for d in $TRAIN; do printf -- "--train %s " "$d"; done)
FT="--amp fp16 --fast --epochs 2 --lr 1e-4 --ema 0.99 --eval-every 250 --snap-evals 3 --distill runs/teacher16 --distill-form softmax --distill-weight 2.0 --i2v-dir runs/multi_clean_tables"
ft() {  # ft <gpu> <base run> <tag> [selection options]
  gpu=$1; base=$2; tag=$3; shift 3
  [ -e "runs/$base-$tag" ] || CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -I scripts/train_nn.py $ALL --init "runs/$base" $FT "$@" --seed 11 --out "runs/$base-$tag" > "runs/$base-$tag.log" 2>&1
}
( ft 0 nn-184 rft --feed-p-dir runs/randp --feed-p-min 0.5; ft 0 nn-184 pft --feed-p-dir runs/randp --feed-p-max 0.1 --feed-frac 0.05 ) &
( ft 1 nn-192 rft --feed-p-dir runs/randp --feed-p-min 0.5; ft 1 nn-192 pft --feed-p-dir runs/randp --feed-p-max 0.1 --feed-frac 0.05 ) &
wait
for r in nn-184-rft nn-184-pft nn-192-rft nn-192-pft; do
  log "$r: $(python3 -c "import json; j = json.load(open('runs/$r/run.json')); print('snap', round(j.get('snap_val', 0), 5), 'a', round(j.get('snap_val_a', 0), 5), 'b', round(j.get('snap_val_b', 0), 5))" 2>/dev/null || echo missing)"
done
.venv/bin/python -I runs/proposals/r25_pair_readout.py data/compact/val --name domain-finetune \
  --pair runs/nn-184-pft/val_scores_snap.npy,runs/nn-184-rft/val_scores_snap.npy \
  --pair runs/nn-192-pft/val_scores_snap.npy,runs/nn-192-rft/val_scores_snap.npy > runs/rft_readout.txt 2>&1
log "read-out pft -> rft: $(grep -o '^verdict: .*' runs/rft_readout.txt | tail -1)"
log DONE
