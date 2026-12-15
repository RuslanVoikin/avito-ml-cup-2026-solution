#!/bin/bash
# Exposure-view pair (research rounds 23/25, 2026-11-14): the view "mean user embedding of the feeds that
# show the item" (runs/coexp_model/expaud, full build: train + val + test lists, items with >= 3 exposures) reaches the cold
# items that have no item2vec / audience vector (25 % of val rows); full-scale val check: within-feed AUC 0.562 (cold 0.577),
# residual over B 0.511 +- 0.004 (cold 0.515 +- 0.007; 0.514 on items NOT in the test lists). AMENDED before any pair or
# family result (research session 11-14 ~09:00 UTC): the twins also carry the skip-gram co-exposure view (runs/coexp_model/
# coexp_sgns, candidates + history): on cold rows the two scores correlate 0.43 and z(expaud) + z(sgns) has a residual over B
# of 0.521 +- 0.006 (each alone 0.515 / 0.514) -> --i2v-flags 3 (own flag per view); the read-out tests the pair of views.
# AMENDED 2 (~09:00 UTC, still before any pair result): the exposure-audience tables also hold HISTORY items: over the multi
# NN group (the twins' reference) the history-side score (mean cos of the candidate's expaud to the history items' expaud)
# has residual 0.518 +- 0.004 on all rows (warm 0.522 +- 0.005) vs the user side 0.504 (cold 0.513) -> CAND_ONLY dropped.
# AMENDED 3 (~09:35 UTC, before any pair result): + --i2v-cos 64:192,192:320 (explicit cos(user, audience) and cos(user,
# exposure audience) inputs): the students under-use cos(user, audience) although the vectors are inputs (cross-fitted
# post-hoc +0.0003 over the multi group), so without it the twins could reject the exposure views falsely; the pair now
# tests the package (views + explicit cosines); a 3-minute CUDA smoke with the twins' exact options runs first.
# Pre-registered (runs/EXPERIMENTS.md, before any family result): the twins copy the family recipe, with --end-by-page only if
# runs/proposals/r25_pair_readout.py calls it "supported" on nn-195->196 / nn-197->198; + runs/expaud_tables (cand + hist) and
# runs/sgns_tables; same seeds (1201 / 1202), teacher-16, one student per GPU, 12 epochs.
# Read-out: r25_pair_readout.py on val, pairs nn-195|196 -> nn-199 and nn-197|198 -> nn-200, same rule. Markers "EXPAUD ...".
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "EXPAUD $*" >> runs/s19_markers.log; }
free_gb() { df -BG --output=avail /workspace | tail -1 | tr -dc '0-9'; }
log "armed (waits for the family and the no-test control)"
until grep -q -E "^T16 (DONE|STOP|FAILED)" runs/s19_markers.log && grep -q -E "^COEXP-NOTEST (DONE|FAILED)" runs/s19_markers.log; do sleep 60; done
grep -q "^T16 DONE" runs/s19_markers.log || { log "not run: the family did not finish"; exit 1; }
for r in nn-195 nn-196 nn-197 nn-198; do [ -f "runs/$r/val_scores_snap.npy" ] || { log "not run: runs/$r/val_scores_snap.npy missing"; exit 1; }; done
# 1. --end-by-page read-out (pre-registered rule)
.venv/bin/python -I runs/proposals/r25_pair_readout.py data/compact/val --name end-by-page \
  --pair runs/nn-195/val_scores_snap.npy,runs/nn-196/val_scores_snap.npy \
  --pair runs/nn-197/val_scores_snap.npy,runs/nn-198/val_scores_snap.npy > runs/t16_end_by_page_readout.txt 2>&1
VERDICT=$(grep -o "^verdict: .*" runs/t16_end_by_page_readout.txt | tail -1)
log "end-by-page read-out: ${VERDICT:-missing}"
EBP=""; A=nn-195; B=nn-197
case "$VERDICT" in "verdict: supported"*) EBP="--end-by-page"; A=nn-196; B=nn-198 ;; esac
log "twins of $A / $B (${EBP:-no end-by-page})"
# 2. disk: spectral co-exposure (GREY), the no-test control, the small-audience tables (nn-194 is re-scored), the clean
#    audience model (its tables exist; deterministic rebuild) and the teacher-16 train re-scores (teacher16 keeps their mean)
rm -rf runs/coexp_model/coexp runs/coexp_model/corpus.txt runs/coexp_notest runs/aud_small_tables runs/aud5_clean_model
rm -f runs/nn-184-trc/train_*_scores.npy runs/nn-192-trc/train_*_scores.npy runs/nn-194-trc/train_*_scores.npy
log "disk freed ($(free_gb) GB free)"
# 3. tables: exposure audience and skip-gram co-exposure, both for candidates AND history items
SPLITS=$(ls -d data/compact/train_*_* | tr '\n' ' ')" data/compact/val data/compact/test"
mkdir -p runs/expaud_tables runs/sgns_tables runs/expaud_logs
for d in $SPLITS; do
  nice -n 5 .venv/bin/python -I scripts/build_i2v_tables.py runs/coexp_model/expaud runs/expaud_tables "$d" > "runs/expaud_logs/$(basename "$d").log" 2>&1 &
done
wait
for d in $SPLITS; do
  nice -n 5 .venv/bin/python -I scripts/build_i2v_tables.py runs/coexp_model/coexp_sgns runs/sgns_tables "$d" > "runs/expaud_logs/sgns_$(basename "$d").log" 2>&1 &
done
wait
[ "$(ls runs/expaud_tables/*_i2v.npz 2>/dev/null | wc -l)" = 10 ] || { log "FAILED: expaud tables"; exit 1; }
[ "$(ls runs/sgns_tables/*_i2v.npz 2>/dev/null | wc -l)" = 10 ] || { log "FAILED: sgns tables"; exit 1; }
[ "$(free_gb)" -ge 5 ] || { log "STOP: only $(free_gb) GB free after the view tables (twins and family need ~4 GB)"; exit 1; }
log "view tables built ($(free_gb) GB free); val: expaud $(grep -o "candidates with a vector [0-9.]*" runs/expaud_logs/val.log), sgns $(grep -o "candidates with a vector [0-9.]*, history events [0-9.]*" runs/expaud_logs/sgns_val.log)"
# 4. the twins (one per GPU)
TRAIN=$(ls -d data/compact/train_*_* | tr '\n' ' ')
ALL=$(for d in $TRAIN; do printf -- "--train %s " "$d"; done)
K="--amp fp16 --ema 0.999 --distill runs/teacher16 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 12 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states"
COMMON="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --hist-mask 0.15 --mask-aux 1.0"
V="--i2v-dir runs/multi_clean_tables,runs/expaud_tables,runs/sgns_tables --i2v-flags 3 --i2v-cos 64:192,192:320"
twin() {  # twin <gpu> <out> <seed>
  CUDA_VISIBLE_DEVICES=$1 .venv/bin/python -I scripts/train_nn.py $ALL $K $V --cross-layers 4 --hist-layers 3 --d 192 $COMMON $EBP --seed "$3" --out "runs/$2" > "runs/$2.log" 2>&1
}
rm -rf runs/smoke-expaud
KS="${K/--eval-every 8000/--eval-every 300}"
CUDA_VISIBLE_DEVICES=0 timeout 1800 .venv/bin/python -I scripts/train_nn.py --train data/compact/train_000_063 $KS $V --max-minutes 3 --cross-layers 4 --hist-layers 3 --d 192 $COMMON $EBP --seed 1 --out runs/smoke-expaud > runs/smoke-expaud.log 2>&1
if [ $? != 0 ] || ! python3 -c "import json,sys; j = json.load(open('runs/smoke-expaud/run.json')); sys.exit(0 if j.get('i2v_flags') == 3 and j.get('i2v_cos') else 1)" 2>/dev/null; then
  log "STOP: CUDA smoke of the twins failed (runs/smoke-expaud.log)"; exit 1
fi
rm -rf runs/smoke-expaud
log "smoke OK"
[ -e runs/nn-199 ] || twin 0 nn-199 1201 &
sleep 60
[ -e runs/nn-200 ] || twin 1 nn-200 1202 &
log "nn-199 (twin of $A) / nn-200 (twin of $B) started"
wait
# a twin that did not finish (e.g. an OOM next to the domain fine-tunes of jobs/s20_rft.sh) is re-run alone on its GPU, same seed
finished() { python3 -c "import json,sys; sys.exit(0 if json.load(open('runs/$1/run.json')).get('snap_val') else 1)" 2>/dev/null; }
for spec in "0 nn-199 1201" "1 nn-200 1202"; do
  set -- $spec
  finished "$2" && continue
  log "$2 did not finish: re-run alone on GPU $1"
  rm -rf "runs/$2"; mv -f "runs/$2.log" "runs/$2.failed.log" 2>/dev/null
  twin "$1" "$2" "$3" &
done
wait
.venv/bin/python -I runs/proposals/r25_pair_readout.py data/compact/val --name expaud \
  --pair runs/$A/val_scores_snap.npy,runs/nn-199/val_scores_snap.npy \
  --pair runs/$B/val_scores_snap.npy,runs/nn-200/val_scores_snap.npy > runs/expaud_pair_readout.txt 2>&1
log "pair read-out: $(grep -o "^verdict: .*" runs/expaud_pair_readout.txt | tail -1)"
log DONE
