#!/bin/bash
# s76 (25.11 ~19:40 UTC; box: jobs/s24_s76.sh):
# speed benchmark of --pack-history / --compile / --prefetch-batches on the s73 polish recipe (init nn-414-last, f5 head,
# multi tables, teacher16 KD, fp16). Isolated code: /workspace/agents/main/speed/{src/avito (nn.py 4108573f), scripts/train_nn.py}
# — production src/ and scripts/ stay untouched (s75 checks their md5). Two chunks per run (train_000_063 + train_064_127,
# 1 epoch; a run is stopped right after its epoch-end val eval, before test scoring); the SECOND chunk's steps / seconds = steady rate (compile time and warm-up fall into the first chunk).
#   V0 production flags                               2 models per GPU (as in the waves)
#   V2 + --pack-history --prefetch-batches            2 per GPU
#   V3 + --pack-history --prefetch-batches --compile  2 per GPU
#   V4 = V3 with ONE model per GPU
# Queue: starts right after s73's GPU work (its "ready for pull" / DONE marker, 5 s polls) and before s75 (s75's pgrep guard
# matches .../scripts/train_nn.py). Runs runs/bench-*: deleted at the end; logs and runs/s76_bench.txt stay.
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "S76 $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
fin() { echo "S76 DONE" >> runs/s19_markers.log; }
PY=.venv/bin/python; SP=/workspace/agents/main/speed
END=$(( $(date +%s) + 6 * 3600 ))
# queue guard: a placeholder whose command line matches the pgrep guards of the other armed jobs (s75), held from arming to the
# end, so s75 cannot slip in between s73's last marker and our first training process; our own wait ignores it
# detached (double fork, not a child of this shell), so the plain `wait`s below do not wait for it (20:07 run hung there)
(setsid bash -c "exec -a 's76-queue-guard-$$ scripts/train_nn.py' sleep 30000" > /dev/null 2>&1 < /dev/null &)
sleep 1; GUARD=$(pgrep -f "s76-queue-guard-$$" | head -1)
trap 'pkill -f "s76-queue-guard-$$"' EXIT
log "armed (pid $$, queue guard $GUARD): speed bench V0-V4 (pack-history / prefetch / compile), after s73's GPU work, before s75"
until grep -Eq "^S73 [0-9]{2}:[0-9]{2} free .*ready for pull \(|^S73 DONE" runs/s19_markers.log; do
  [ "$(date +%s)" -ge "$END" ] && { log "STOP: s73 never finished"; fin; exit 1; }; sleep 5; done
until ! pgrep -f "[s]cripts/(train|rescore)_nn.py|[t]rain_nn_hv.py|[t]rain_nn_valft.py|[t]rain_nn_nx.py|[t]rain_nn_redraw.py|[s]core_rulermask|[h]v_run.py|[n]x_run.py" \
      | xargs -r -n1 ps -o cmd= -p | grep -v s76-queue-guard | grep -q .; do sleep 5; done
[ "$(md5sum < $SP/src/avito/nn.py | cut -c1-8)" = 4108573f ] && [ "$(md5sum < $SP/scripts/train_nn.py | cut -c1-8)" = df84eca7 ] \
  || { log "STOP: unexpected speed-copy md5"; fin; exit 1; }
[ -f runs/s76-init/model.pt ] || { log "STOP: runs/s76-init missing"; fin; exit 1; }
log "GPUs free, start"
BASE="--train data/compact/train_000_063 --train data/compact/train_064_127 --amp fp16 --ema 0.999 --eval-every 100000 --fast --end-bias --epochs 1 --lr 1e-4"
REC="--i2v-dir runs/multi_clean_tables --i2v-cos 64:192 --xfeat-dir /workspace/avito/xfeat_f5n --xfeat-host --stop-aux 0.3 --f5-head 64 --f5-head-in static \
--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --mask-aux 1.0 --hist-mask 0.15 \
--distill runs/teacher16 --distill-form softmax --distill-weight 2.0 --polish --init runs/s76-init"
# one GPU OUT SEED FLAGS: trains both chunks + the epoch-end val eval, then stops the run (no test scoring)
one() { CUDA_VISIBLE_DEVICES=$1 $PY -I $SP/scripts/train_nn.py $BASE $REC --seed $3 $4 --out runs/bench-$2 > runs/bench-$2.log 2>&1 &
  local p=$!; while kill -0 $p 2>/dev/null; do grep -q '"epoch0-end"' runs/bench-$2.log && { kill $p; break; }; sleep 5; done; wait $p 2>/dev/null; }
quad() { local tag=$1 flags=$2; log "$tag: $flags"
  one 0 $tag-a 1 "$flags" & one 0 $tag-b 2 "$flags" & one 1 $tag-c 3 "$flags" & one 1 $tag-d 4 "$flags" & wait; }
[ -n "$SKIP_V0" ] && [ -f runs/bench-v0-a.log ] && log "v0: kept from the 20:07 run" || quad v0 ""
quad v2 "--pack-history --prefetch-batches"
quad v3 "--pack-history --prefetch-batches --compile"
log "v4: --pack-history --prefetch-batches --compile, one model per GPU"
one 0 v4-a 1 "--pack-history --prefetch-batches --compile" & one 1 v4-c 3 "--pack-history --prefetch-batches --compile" & wait
for f in runs/bench-v?-?.log; do
  steps=$(grep -o '"chunk_steps": [0-9]*, "train_s": [0-9.]*' $f | sed -E 's/"chunk_steps": ([0-9]*), "train_s": ([0-9.]*)/\1\/\2s/' | tr '\n' ' ')
  val=$(grep -o '"tag": "epoch0-end"[^}]*' $f | grep -o '"loss": [0-9.]*\|"val": [0-9.]*' | tr '\n' ' ')
  echo "$(basename $f .log): chunks $steps| $val | tracebacks $(grep -c Traceback $f) | OOM $(grep -ci 'out of memory' $f)"
done > runs/s76_bench.txt
rm -rf runs/bench-v?-? runs/s76-init
log "done: $(tr '\n' ';' < runs/s76_bench.txt)"
log "bench done; free $(df -BM --output=avail /workspace | tail -1 | tr -dc 0-9) MB; results runs/s76_bench.txt; next: s73 wave T0"

# ---- s73's wave T0, moved behind the bench (25.11 ~19:45 UTC: get the numbers an hour earlier, T0 later) ----
# s73 skipped T0 (placeholder dirs runs/nn-1331..1334 made its four runs refuse to start); here the same wave, verbatim from
# jobs/s24_s73.sh (production scripts/train_nn.py 85b890df, T masks, seeds 3111-3114), inits = runs/nn-41x-last restored from copies runs/s77-nn-41x-last
# (md5-identical to s73's nn-41x-last, which s73 deletes). Our queue guard stays up, so s75 still waits for this.
[ "$(md5sum < src/avito/nn.py | cut -c1-8)" = 3dca47ad ] && [ "$(md5sum < scripts/train_nn.py | cut -c1-8)" = 85b890df ] \
  || { log "T0: STOP: unexpected production code md5"; fin; exit 1; }
for r in 1331 1332 1333 1334; do
  [ -d runs/nn-$r ] && [ -z "$(ls -A runs/nn-$r)" ] || { log "T0: STOP: runs/nn-$r is not the empty placeholder"; fin; exit 1; }
  rmdir runs/nn-$r
done
for b in 411 412 413 414; do  # s73 deleted runs/nn-41x-last: restore them from the copies (same names -> the same run.json "init")
  [ -f runs/s77-nn-$b-last/model.pt ] || { log "T0: STOP: runs/s77-nn-$b-last missing"; fin; exit 1; }
  [ -e runs/nn-$b-last ] || cp -r runs/s77-nn-$b-last runs/nn-$b-last
  [ "$(md5sum < runs/nn-$b-last/model.pt)" = "$(md5sum < runs/s77-nn-$b-last/model.pt)" ] || { log "T0: STOP: nn-$b-last differs from its copy"; fin; exit 1; }
done
EXP=/workspace/agents/main/export_ruler_cache.py; LM=/workspace/agents/main/lm
freem() { df -BM --output=avail /workspace | tail -1 | tr -dc 0-9; }
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
SPL=$(for d in data/compact/train_*_*; do printf -- "--score-split %s " "$d"; done)
BASE="--amp fp16 --ema 0.999 --eval-every 8000 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states --epochs 2 --lr 1e-4"
KD16="--distill runs/teacher16 --distill-form softmax --distill-weight 2.0"
COMMON="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --mask-aux 1.0 --hist-mask 0.15"
HD="--f5-head 64 --f5-head-in static"
HO="--holdout-randp runs/randp --holdout-thr 0.5"
TM="--i2v-age-mask 0.009,0.025,0.50,0.88 --i2v-hist-mask 0.657,0.688,0.757,0.842,0.918,1.0"
vn() { echo "--i2v-dir runs/multi_clean_tables --i2v-cos 64:192 --xfeat-dir $1 --xfeat-host --stop-aux 0.3"; }
ft() { CUDA_VISIBLE_DEVICES=$1 MASK_REDRAW=$7 $PY -I $6 $ALL $BASE $(vn $5) $HD $HO $COMMON $KD16 $8 --polish --init runs/$3-last --seed $4 \
    --out "runs/$2" > "runs/$2.log" 2>&1; }
s_plain() { CUDA_VISIBLE_DEVICES=$1 $PY -I scripts/rescore_nn.py --run runs/$2 --snap-states 6 --skip-test --heldout-randp runs/randp $SPL --out runs/$2-ho > runs/$2-ho.log 2>&1; }
s_lmr() { [ -f runs/lm_mask_ruler/OK ] || return 0; CUDA_VISIBLE_DEVICES=$1 $PY -I $LM/score_rulermask_lm.py --flags runs/lm_mask_ruler -- --run runs/$2 --skip-test --heldout-randp runs/randp $SPL --out runs/$2-holmr > runs/$2-holmr.log 2>&1; }
s_lag() { [ -f runs/lagval/HYBRID_OK ] || return 0; CUDA_VISIBLE_DEVICES=$1 $PY -I scripts/rescore_nn.py --run runs/$2 --skip-test --i2v-dir runs/lagval/tables --out runs/$2-vlag > runs/$2-vlag.log 2>&1; }
two() { local fn=$1; shift; while [ $# -gt 0 ]; do $fn 0 $1 & [ $# -gt 1 ] && $fn 1 $2 & wait; shift; [ $# -gt 0 ] && shift; done; }
label=T0; xdir=/workspace/avito/xfeat_f5n; trainer=scripts/train_nn.py; redraw=0; extra="$TM"
outs=(nn-1331 nn-1332 nn-1333 nn-1334); seeds=(3111 3112 3113 3114); done_runs=""; ho=""; lmr=""
log "wave T0 (s73's, moved here): ${outs[*]} seeds ${seeds[*]} (xfeat $(basename $xdir), redraw $redraw)"
ft 0 ${outs[0]} nn-411 ${seeds[0]} $xdir $trainer $redraw "$extra" & sleep 60; ft 0 ${outs[1]} nn-412 ${seeds[1]} $xdir $trainer $redraw "$extra" & sleep 60
ft 1 ${outs[2]} nn-413 ${seeds[2]} $xdir $trainer $redraw "$extra" & sleep 60; ft 1 ${outs[3]} nn-414 ${seeds[3]} $xdir $trainer $redraw "$extra" & wait
for w in "${outs[@]}"; do
  if [ -f runs/$w/val_scores_snap.npy ] && [ -f runs/$w/test_scores_snap.npy ]; then done_runs="$done_runs $w"
    log "$w: $($PY -I -c "import json; j = json.load(open('runs/$w/run.json')); print('snap_val', round(j.get('snap_val', 0), 5), 'xfeat', j.get('xfeat_dir'), 'age_mask', j.get('i2v_age_mask'), 'seed', j.get('seed'))" 2>/dev/null); redraw $(grep -c mask_redraw runs/$w.log)"
  else log "WARN: $w did not finish ($(tail -1 runs/$w.log | cut -c1-120))"; fi; done
if [ -n "$done_runs" ]; then
  two s_plain $done_runs; for w in $done_runs; do [ -f runs/$w-ho/run.json ] && ho="$ho $w"; done
  [ -n "$ho" ] && { nice -n 19 env OMP_NUM_THREADS=2 $PY -I $EXP $ho > runs/s73_export_$label.log 2>&1 && { for w in $ho; do rm -rf runs/$w-ho; done; } || log "$label: plain export FAILED"; }
  for w in $done_runs; do rm -f runs/$w/snap_states.pt; done
  two s_lmr $done_runs; for w in $done_runs; do [ -f runs/$w-holmr/run.json ] && lmr="$lmr $w"; done
  [ -n "$lmr" ] && { LM_FLAGS=/workspace/avito/runs/lm_mask_ruler LM_OUT=/workspace/agents/main/ruler_cache_lmr LM_SUFFIX=-holmr nice -n 19 env OMP_NUM_THREADS=2 \
      $PY -I $LM/export_ruler_cache_lm.py $lmr > runs/s73_export_lmr_$label.log 2>&1 && { for w in $lmr; do rm -rf runs/$w-holmr; done; } || log "$label: LMr export FAILED"; }
  two s_lag $done_runs
fi
rm -rf runs/s77-nn-41?-last runs/nn-411-last runs/nn-412-last runs/nn-413-last runs/nn-414-last
log "T0: done (plain:$ho | LMr:$lmr), free $(freem) MB; ready for pull ($done_runs )"
fin
