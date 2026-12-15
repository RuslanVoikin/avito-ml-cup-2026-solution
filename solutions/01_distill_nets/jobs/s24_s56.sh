#!/bin/bash
# s56 (23.11 ~10:15 MSK): masked-ruler check of the causal-SSL arm (s52 nn-534 vs its twin nn-414).
# Why: n104 read CS as SUPPORTED on the PLAIN ruler (+0.00123 ± 0.00040, log-rank t 2.94; val −0.00018 ± 0.00082), but s52 ran no masked
#   ruler (test vector coverage) and the coverage-reweighted plain slices were negative (−0.0015 ± 0.002, noisy).
# What: nn-534's snapshot states were removed by s55 v2 -> BOTH runs are rescored from their model.pt (snap 0), plain AND masked, under the
#   names nn-534m / nn-414m (no collision with the snap-6 cache members). nn-414m with the original code; nn-534m with the s52 search patch
#   (models trained with --ssl-causal need it), restored right after (also on any exit).
# Read (local jobs/local/n110_s56_read.sh): masked pair nn-534m − nn-414m. GO for a confirmation night if masked >= 0 (point estimate) and the
#   plain model.pt pair keeps a plus (>= +0.0006); CLOSE CS if masked <= −0.0006 (≈ −1.5 se); in between: no evidence (decide on cost).
# ≈ 15–20 min GPU after S55 DONE; then "S56 HH:MM ready for pull (nn-534m nn-414m)", waits <= 60 min for S56_PULLED, then S56 DONE.
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "S56 $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
fin() { echo "S56 DONE" >> runs/s19_markers.log; }
PY=.venv/bin/python
T=/workspace/agents/research_1119/maskruler; EXP=/workspace/agents/main/export_ruler_cache.py
P=/workspace/agents/main/search_1121; NN_ORIG=3dca47ad; TR_ORIG=85b890df; NN_NEW=366c2593; TR_NEW=cb88186f
log "armed (pid $$): masked check of causal SSL (nn-534 vs nn-414, both from model.pt), waits for S55 DONE"
END=$(date -d "2026-11-23 13:30 UTC" +%s)
until grep -q "^S55 DONE" runs/s19_markers.log && ! pgrep -f "[s]cripts/(train|rescore)_nn.py|[s]core_rulermask" > /dev/null; do
  [ "$(date +%s)" -ge "$END" ] && { log "STOP: S55 never finished"; fin; exit 1; }; sleep 30; done
[ "$(md5sum < src/avito/nn.py | cut -c1-8)" = $NN_ORIG ] && [ "$(md5sum < scripts/train_nn.py | cut -c1-8)" = $TR_ORIG ] \
  || { log "STOP: unexpected code md5"; fin; exit 1; }
for f in runs/nn-534/model.pt runs/nn-534/run.json runs/nn-414/model.pt runs/nn-414/run.json $P/nn_search.py $P/train_nn_search.py \
         $P/orig_nn_$NN_ORIG.py $P/orig_train_nn_$TR_ORIG.py $T/score_rulermask.py $T/export_ruler_cache_masked.py $EXP; do
  [ -f $f ] || { log "STOP: $f missing"; fin; exit 1; }; done
[ "$(md5sum < $P/nn_search.py | cut -c1-8)" = $NN_NEW ] && [ "$(md5sum < $P/train_nn_search.py | cut -c1-8)" = $TR_NEW ] \
  && [ "$(md5sum < $P/orig_nn_$NN_ORIG.py | cut -c1-8)" = $NN_ORIG ] && [ "$(md5sum < $P/orig_train_nn_$TR_ORIG.py | cut -c1-8)" = $TR_ORIG ] \
  || { log "STOP: patch / backup md5 wrong"; fin; exit 1; }
for r in nn-534m nn-414m; do { [ -e runs/$r-ho ] || [ -e runs/$r-hom ]; } && { log "STOP: runs/$r-ho(m) exists"; fin; exit 1; }; done
free=$(df -BM --output=avail /workspace | tail -1 | tr -dc 0-9); [ "${free:-0}" -ge 700 ] || { log "STOP: only ${free} MB free"; fin; exit 1; }
SPL=$(for d in data/compact/train_*_*; do printf -- "--score-split %s " "$d"; done)
sp() { CUDA_VISIBLE_DEVICES=$1 $PY -I scripts/rescore_nn.py --run runs/$2 --skip-test --heldout-randp runs/randp $SPL --out runs/$3-ho > runs/$3-ho.log 2>&1; }
sm() { CUDA_VISIBLE_DEVICES=$1 $PY -I $T/score_rulermask.py -- --run runs/$2 --skip-test --heldout-randp runs/randp $SPL --out runs/$3-hom > runs/$3-hom.log 2>&1; }
restore() { cp $P/orig_nn_$NN_ORIG.py src/avito/nn.py && cp $P/orig_train_nn_$TR_ORIG.py scripts/train_nn.py \
  && log "original code restored (nn $(md5sum < src/avito/nn.py | cut -c1-8), train_nn $(md5sum < scripts/train_nn.py | cut -c1-8))"; }
log "start: nn-414 plain (GPU0) + masked (GPU1), original code"
sp 0 nn-414 nn-414m & sm 1 nn-414 nn-414m & wait
cp $P/nn_search.py src/avito/nn.py && cp $P/train_nn_search.py scripts/train_nn.py && trap restore EXIT
log "search patch deployed (nn $(md5sum < src/avito/nn.py | cut -c1-8)); nn-534 plain (GPU0) + masked (GPU1)"
sp 0 nn-534 nn-534m & sm 1 nn-534 nn-534m & wait
restore && trap - EXIT
OKP=""; OKM=""; for r in nn-414m nn-534m; do
  [ -f runs/$r-ho/run.json ] && OKP="$OKP $r" || log "WARN: no plain $r ($(tail -1 runs/$r-ho.log | cut -c1-150))"
  [ -f runs/$r-hom/run.json ] && OKM="$OKM $r" || log "WARN: no masked $r ($(tail -1 runs/$r-hom.log | cut -c1-150))"; done
[ -n "$OKP" ] && { nice -n 19 env OMP_NUM_THREADS=2 $PY -I $EXP $OKP > runs/s56_export.log 2>&1 \
  && { log "plain export done ($OKP )"; for r in $OKP; do rm -rf runs/$r-ho; done; } || log "plain export FAILED ($(tail -1 runs/s56_export.log | cut -c1-150))"; }
[ -n "$OKM" ] && { nice -n 19 env OMP_NUM_THREADS=2 $PY -I $T/export_ruler_cache_masked.py $OKM > runs/s56_export_masked.log 2>&1 \
  && { log "masked export done ($OKM )"; for r in $OKM; do rm -rf runs/$r-hom; done; } || log "masked export FAILED ($(tail -1 runs/s56_export_masked.log | cut -c1-150))"; }
log "ready for pull (plain:$OKP | masked:$OKM )"
t0=$(date +%s)
until [ -f runs/S56_PULLED ]; do [ $(( $(date +%s) - t0 )) -ge 3600 ] && { log "no S56_PULLED within 60 min -> release the box"; break; }; sleep 30; done
fin
