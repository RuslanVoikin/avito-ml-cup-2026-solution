#!/bin/bash
# s83 (27.11 ~23:30 MSK;
# box: jobs/s24_s83.sh): a PRODUCTION family without train-only position terms, after H5.
# Why: s82 NT (no pos table, no end-bias, no stop-aux) passed its pre-registered bar: plain ruler +0.00102 (t 3.0), masked +0.00057, val
#   −0.0002; within-feed corr with the base 0.974 vs 0.978 seed-to-seed (more diverse than a seed). NP (table only) was rejected.
# Stage 1 = base, from scratch on ALL train chunks (no ruler hold-out; val is untouched): the s82 NT recipe minus --holdout-randp:
#   nn-1511..1514, seeds 3111-3114, 12 epochs, teacher16 KD 2.0, xfeat_f5n, multi_clean vectors + cos, f5 head, 4+3 d192, hist-mask 0.15.
# Stage 2 = the production T-polish (s66 / T4: 2 epochs, lr 1e-4, --polish, test-faithful vector masks) from each base's LAST snapshot
#   state, still with --pos-prior 0 and without end-bias / stop-aux: nn-1521..1524. ARCH is passed explicitly (s61 / s80 polishes failed
#   without it); a <= 8-min polish smoke must reach its first chunk (else --no-compile, else no polish: the bases stay usable).
# Code: the s81 patch files through cs_run.py (causal SSL off = the plain local code nn 4108573f / train_nn d9dc7c8f), as s82.
# Output for the mix: runs/nn-151x and nn-152x {val,test}_scores_snap.npy. No ruler (full data). Mix weights from val only (no public
# fitting). Cost ≈ 5.8 h base + ≈ 1 h polish ≈ $8.5. End: "S83 HH:MM free ... ready for pull (...)", waits <= 60 min for runs/S83_PULLED.
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "S83 $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
fin() { echo "S83 DONE" >> runs/s19_markers.log; }
freem() { df -BM --output=avail /workspace | tail -1 | tr -dc 0-9; }
PY=.venv/bin/python; P=/workspace/agents/main/cs
R=(nn-1511 nn-1512 nn-1513 nn-1514); Q=(nn-1521 nn-1522 nn-1523 nn-1524); SEEDS=(3111 3112 3113 3114); GPUS=(0 0 1 1)
NT="--hist-mask 0.15 --pos-prior 0"
log "armed (pid $$): production family WITHOUT position terms: base nn-1511..1514 (full data) -> T-polish nn-1521..1524, after ${S83_AFTER:-nothing}"
MARK0=$(wc -l < runs/s19_markers.log)
if [ -n "${S83_AFTER:-}" ]; then
  END=$(( $(date +%s) + 8 * 3600 ))
  until tail -n +$((MARK0 + 1)) runs/s19_markers.log | grep -Eq "^${S83_AFTER} [0-9]{2}:[0-9]{2} (export: |free ).*ready for pull|^${S83_AFTER} DONE"; do
    [ "$(date +%s)" -ge "$END" ] && { log "STOP: ${S83_AFTER} never finished"; fin; exit 1; }; sleep 60; done
  log "after ${S83_AFTER}"
fi
until ! pgrep -f "[0]4_train_member.py|[0]5_build_teacher.py|[s]cripts/(train|rescore)_nn.py|[t]rain_nn_[a-z]*.py|[s]core_rulermask|[a-z]*_run.py" > /dev/null; do sleep 30; done
log "GPUs free"
[ "$(md5sum < $P/out/nn_cs.py | cut -c1-8)" = efa9aa6d ] && [ "$(md5sum < $P/out/train_nn_cs.py | cut -c1-8)" = 835b556e ] || { log "STOP: patch md5"; fin; exit 1; }
for r in "${R[@]}" "${Q[@]}" s83-smoke-0 s83-smoke-1 s83-smoke-2 s83-smoke-3 s83-psmoke; do [ -e runs/$r ] && { log "STOP: runs/$r exists"; fin; exit 1; }; done
[ "$(ls runs/teacher16/train_*_scores.npy 2>/dev/null | wc -l)" = 8 ] || { log "STOP: runs/teacher16 incomplete"; fin; exit 1; }
free=$(freem); [ "${free:-0}" -ge 4000 ] || { log "STOP: only ${free} MB free"; fin; exit 1; }
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
KD16="--distill runs/teacher16 --distill-form softmax --distill-weight 2.0"
KD12="--amp fp16 --ema 0.999 $KD16 --eval-every 8000 --epochs 12 --fast --snap-evals 6 --snap-evals-long 12 --save-snap-states"
COMMON="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --mask-aux 1.0"
VN="--i2v-dir runs/multi_clean_tables --i2v-cos 64:192 --xfeat-dir /workspace/avito/xfeat_f5n --xfeat-host"
HD="--f5-head 64 --f5-head-in static"
ARCH="--cross-layers 4 --hist-layers 3 --d 192"
TMASK="--i2v-age-mask 0.009,0.025,0.50,0.88 --i2v-hist-mask 0.657,0.688,0.757,0.842,0.918,1.0"
POL="--amp fp16 --ema 0.999 $KD16 --eval-every 8000 --epochs 2 --lr 1e-4 --fast --snap-evals 6 --snap-evals-long 12"
TRN="$PY -I $P/cs_run.py patched $P/out/train_nn_cs.py"
# ---- base smoke: as s82 (all four at once for <= 10 min; the position table must print as zeros; no crash / OOM)
smoke() { local extra=$1 i p0 p1 MON rc; rm -rf runs/s83-smoke-0 runs/s83-smoke-1 runs/s83-smoke-2 runs/s83-smoke-3
  ( nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -l 5 > runs/s83-smoke.mem ) & MON=$!
  for i in 0 1 2 3; do
    ( CUDA_VISIBLE_DEVICES=${GPUS[$i]} timeout 600 $TRN $ALL $KD12 $VN $HD $ARCH $COMMON $NT $extra --seed ${SEEDS[$i]} \
        --out runs/s83-smoke-$i > runs/s83-smoke-$i.log 2>&1; echo $? > runs/s83-smoke-$i.rc ) &
    sleep 20
  done
  for p in $(jobs -p); do [ "$p" = "$MON" ] || wait "$p"; done; kill $MON 2>/dev/null
  SMOKE_OK=1; OOM0=0; OOM1=0
  for i in 0 1 2 3; do
    rc=$(cat runs/s83-smoke-$i.rc 2>/dev/null)
    if grep -q -i "out of memory" runs/s83-smoke-$i.log; then [ ${GPUS[$i]} = 0 ] && OOM0=1 || OOM1=1
    elif [ -n "$(grep -m1 'position prior at' runs/s83-smoke-$i.log | sed 's/.*200://' | tr -d ' .[]0\n-')" ] \
         || ! grep -q 'position prior at' runs/s83-smoke-$i.log || [ "$rc" != 124 ]; then SMOKE_OK=0; fi
  done
  p0=$(awk -F', ' '$1 == 0 {print $2}' runs/s83-smoke.mem | sort -n | tail -1); p1=$(awk -F', ' '$1 == 1 {print $2}' runs/s83-smoke.mem | sort -n | tail -1)
  PEAK0=${p0:-99999}; PEAK1=${p1:-99999}
  log "smoke '${extra}': ok ${SMOKE_OK} (exit codes $(cat runs/s83-smoke-?.rc 2>/dev/null | tr '\n' ' '); OOM GPU0 ${OOM0} GPU1 ${OOM1}), peak GPU0 ${PEAK0} MiB, GPU1 ${PEAK1} MiB"
  grep -h -m1 -E "Error|error" runs/s83-smoke-*.log | head -n 2 | cut -c1-160 | while read -r line; do log "  smoke error: $line"; done
  rm -rf runs/s83-smoke-0 runs/s83-smoke-1 runs/s83-smoke-2 runs/s83-smoke-3; }
SPEED=""
smoke ""
if [ "$SMOKE_OK" != 1 ]; then SPEED="--no-compile"; smoke "$SPEED"; fi
[ "$SMOKE_OK" = 1 ] || { log "STOP: smoke failed with and without compile (runs/s83-smoke-*.log)"; fin; exit 1; }
seq0=$OOM0; seq1=$OOM1; [ "$PEAK0" -le 23800 ] || seq0=1; [ "$PEAK1" -le 23800 ] || seq1=1
run() { local i=$1
  CUDA_VISIBLE_DEVICES=${GPUS[$i]} $TRN $ALL $KD12 $VN $HD $ARCH $COMMON $NT $SPEED --seed "${SEEDS[$i]}" --out "runs/${R[$i]}" \
    > "runs/${R[$i]}.log" 2>&1; }
gpu_lane() { local a=$1 b=$2 sequential=$3
  if [ "$sequential" = 1 ]; then run $a; run $b; else run $a & sleep 60; run $b & wait; fi; }
log "base ${R[*]} (seeds ${SEEDS[*]}, all train chunks) '$SPEED' -> GPU0 $( [ $seq0 = 1 ] && echo sequential || echo parallel ), GPU1 $( [ $seq1 = 1 ] && echo sequential || echo parallel )"
gpu_lane 0 1 $seq0 & sleep 60; gpu_lane 2 3 $seq1 & wait
OK=""; for w in "${R[@]}"; do
  if [ -f runs/$w/val_scores_snap.npy ] && [ -f runs/$w/test_scores_snap.npy ]; then OK="$OK $w"
    log "$w: $($PY -I -c "import json; j = json.load(open('runs/$w/run.json')); print('snap_val', round(j.get('snap_val', 0), 5), 'pos_prior', j.get('pos_prior'), 'stop_aux', j.get('stop_aux', 0), 'holdout', j.get('holdout_thr'), 'seed', j.get('seed'), 'min', round(j.get('minutes', 0)))" 2>/dev/null)"
  else log "WARN: $w did not finish ($(grep -m1 -i 'out of memory\|error' runs/$w.log | cut -c1-120) $(tail -1 runs/$w.log | cut -c1-100))"; fi; done
[ -n "$OK" ] || { log "no base run finished"; fin; exit 1; }
# ---- stage 2: T-polish from the last snapshot state
for i in 0 1 2 3; do b=${R[$i]}
  [ -f runs/$b/snap_states.pt ] || continue
  mkdir -p runs/$b-last && cp runs/$b/run.json runs/$b-last/run.json
  $PY -I -c "import torch; s = torch.load('runs/$b/snap_states.pt', map_location='cpu', weights_only=True); torch.save(s[-1], 'runs/$b-last/model.pt'); print(len(s))" \
    > runs/$b-last/extract.log 2>&1 || { log "WARN: last state of $b not extracted"; rm -rf runs/$b-last; }
done
pol() { local gpu=$1 i=$2 extra=$3
  CUDA_VISIBLE_DEVICES=$gpu $TRN $ALL $POL $VN $HD $ARCH $COMMON $NT $TMASK $extra --polish --init runs/${R[$i]}-last --seed "${SEEDS[$i]}" \
    --out "runs/${Q[$i]}" > "runs/${Q[$i]}.log" 2>&1; }
first=""; for i in 0 1 2 3; do [ -f runs/${R[$i]}-last/model.pt ] && { first=$i; break; }; done
PSPEED="$SPEED"; POL_OK=0
if [ -n "$first" ]; then
  for extra in "$SPEED" "--no-compile"; do
    rm -rf runs/s83-psmoke
    CUDA_VISIBLE_DEVICES=0 timeout 480 $TRN $ALL $POL $VN $HD $ARCH $COMMON $NT $TMASK $extra --polish --init runs/${R[$first]}-last \
      --seed "${SEEDS[$first]}" --out runs/s83-psmoke > runs/s83-psmoke.log 2>&1
    if grep -q '"chunk_steps"' runs/s83-psmoke.log; then PSPEED="$extra"; POL_OK=1; break; fi
    log "polish smoke '$extra' failed: $(grep -m1 -E 'Error|error' runs/s83-psmoke.log | cut -c1-150)"
  done
  rm -rf runs/s83-psmoke
fi
if [ "$POL_OK" = 1 ]; then
  log "polish smoke ok '$PSPEED' -> T-polish ${Q[*]}"
  ( for i in 0 1; do [ -f runs/${R[$i]}-last/model.pt ] && { pol 0 $i "$PSPEED" & sleep 60; }; done; wait ) &
  ( sleep 30; for i in 2 3; do [ -f runs/${R[$i]}-last/model.pt ] && { pol 1 $i "$PSPEED" & sleep 60; }; done; wait ) &
  wait
  for i in 0 1 2 3; do w=${Q[$i]}
    if [ -f runs/$w/val_scores_snap.npy ] && [ -f runs/$w/test_scores_snap.npy ]; then OK="$OK $w"
      log "$w: $($PY -I -c "import json; j = json.load(open('runs/$w/run.json')); print('snap_val', round(j.get('snap_val', 0), 5), 'polish', j.get('polish'), 'init', j.get('init'), 'age_mask', j.get('i2v_age_mask'), 'pos_prior', j.get('pos_prior'), 'min', round(j.get('minutes', 0)))" 2>/dev/null)"
    else log "WARN: $w did not finish ($(grep -m1 -i 'out of memory\|error' runs/$w.log | cut -c1-120) $(tail -1 runs/$w.log | cut -c1-100))"; fi
  done
else
  log "WARN: no T-polish (smoke failed or no last state); the bases are the family"
fi
for b in "${R[@]}"; do rm -rf runs/$b-last; rm -f runs/$b/snap_states.pt; done
log "free $(freem) MB; ready for pull ($OK )"
t0=$(date +%s)
until [ -f runs/S83_PULLED ]; do [ $(( $(date +%s) - t0 )) -ge 3600 ] && { log "no S83_PULLED within 60 min"; break; }; sleep 30; done
fin
