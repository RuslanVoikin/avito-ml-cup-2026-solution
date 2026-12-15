#!/bin/bash
# s52 DRAFT (2026-11-22 3-hour session; NOT ARMED; after s50): "search night v2" for the three untested model
# ideas with code ready, weighted by the 22.11 error map (cold candidates = 54 % of 124's val NDCG loss, ranked worse: 22 % vs 14 % badly placed),
# read on the held-out RULER (5x the precision of val), as hold-out twins of the S31 hold-out family nn-411..414 (seeds 3101-3104):
#   nn-531 (3101, twin of 411) and nn-532 (3102, twin of 412): --cold-adapter 2 (MoE experts for candidates without a behavioural vector,
#     the user's 15.11 article (MoE-IGR, CIKM 2025); built 15.11, never trained; zero-init -> starts as the twin)
#     — WITHOUT --i2v-age-mask (its 15.11 design partner; the age mask was closed by s47d): the experts learn from the natural train cold rows
#   nn-533 (3103, twin of 413): --attn-embed 8 (decoupled attention embeddings, DARE / DSI-TIN; archlit_1119)
#   nn-534 (3104, twin of 414): --hist-mask 0 --ssl-causal 1 (causal next-event InfoNCE instead of the masked one; litgpu_1117)
# Code: /workspace/agents/main/search_1121/{nn_search.py 366c2593, train_nn_search.py cb88186f} = box nn 3dca47ad + attn_embed + ssl_causal /
# cross_gate and box train_nn 85b890df + the same options (hand-merged 11-21 night; CPU smoke runs/agents/main/search_1121/smoke_search.out:
# defaults bit-identical to the box code, both options train end to end with every aux loss, rescoring with the patched nn reproduces).
# The patch stays deployed through the held-out RESCORING (attn_embed changes the architecture) and is restored right after.
# Memory: each pair is smoke-tested on its own GPU; a pair peaking above 23.8 GB trains its first student only.
# Pre-registered read (local puller n101): per arm, ruler pairs 52x − 41x (log-rank + NDCG, all / contiguous) and val pairs;
#   SUPPORTED if pooled ruler log-rank t >= 2 and NDCG >= +0.0002 with val >= −0.0003 → roll the option out to the production families;
#   REJECTED if t <= −2; otherwise no evidence (the students stay hold-out S31 seeds, unused in finals).
# Cost ≈ 8.5 h training + ≈ 0.7 h rescoring / export ≈ 9.5 h × $1.196/h ≈ $11.4 (credit 11-21 00:55 MSK $35.99, s44 still needs ≈ $10).
# ARMING (only with a separate decision, after s44 is pulled):
#   1. scp runs/agents/main/search_1121/{nn_search.py,train_nn_search.py} avito:/workspace/agents/main/search_1121/ (md5 = NN_NEW / TR_NEW below);
#   2. copy this file as jobs/s24_s52.sh on the box (the s24_ prefix keeps the finalizer from treating the box as idle);
#   3. the running local finalizer has deadline 2026-11-21 12:00 UTC (it would STOP the box mid-training): look up its PID, kill that numeric PID
#      in a separate command, restart scripts/night_finalize.sh BOX_ID BOX_PORT root@BOX_IP "2026-11-22 06:00 UTC" s24_ (credit guard stays);
#   4. on the box: setsid -f nohup bash jobs/s24_s52.sh > runs/s24_s52.out 2>&1 < /dev/null;  locally: n104 (jobs/local/n104_s52_read_draft.sh).
# RE-CUT 2026-11-22 ~21:40 MSK (before any GPU work; literature rule of 11-16: never run --cold-adapter without --i2v-age-mask, otherwise
# 'no vector' means rare on train but new on test and the adapter learns a dud correction): nn-531 = cold adapter + age mask (twin of 411),
# nn-532 = age mask alone (twin of 412) -> adapter effect = (531 - 411) - (532 - 412); 533 / 534 unchanged.
# ARMED 2026-11-22 ~20:35 MSK by the main line: chained AFTER s54 (waits for "S54 DONE" and no
# train / rescore process; STOP if s54 has not finished by 23.11 12:00 UTC); free-disk threshold 2 GB (≈ 3.2 GB expected after s54; s52 needs ≈ 1.8 GB).
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "S52 $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
fin() { echo "S52 DONE" >> runs/s19_markers.log; }
P=/workspace/agents/main/search_1121
NN_ORIG=3dca47ad; TR_ORIG=85b890df; NN_NEW=366c2593; TR_NEW=cb88186f
R=(nn-531 nn-532 nn-533 nn-534); SEEDS=(3101 3102 3103 3104); GPUS=(0 0 1 1)
AM="--i2v-age-mask 0.009,0.025,0.50,0.88"   # train-time vector masking of young listings (test-like coverage), as in s47d
ARMS=("--hist-mask 0.15 --cold-adapter 2 $AM" "--hist-mask 0.15 $AM" "--hist-mask 0.15 --attn-embed 8" "--hist-mask 0 --ssl-causal 1")
log "armed (pid $$): search night v2b (531 = cold adapter + age mask, twin of 411; 532 = age mask alone, twin of 412; 533 attn-embed, twin of 413; 534 causal SSL, twin of 414), hold-out, ruler read"
END=$(date -d "2026-11-23 12:00 UTC" +%s)
until grep -q "^S54 DONE" runs/s19_markers.log && ! pgrep -f "[s]cripts/(train|rescore)_nn.py" > /dev/null; do
  [ "$(date +%s)" -ge "$END" ] && { log "STOP: S54 never finished"; fin; exit 1; }; sleep 60; done
log "start: S54 done, GPUs free"
for r in "${R[@]}"; do [ -e runs/$r ] && { log "STOP: runs/$r exists"; fin; exit 1; }; done
[ "$(ls runs/randp/train_*_randp.npy 2>/dev/null | wc -l)" = 8 ] || { log "STOP: runs/randp incomplete"; fin; exit 1; }
[ "$(ls runs/teacher16/train_*_scores.npy 2>/dev/null | wc -l)" = 8 ] || { log "STOP: runs/teacher16 incomplete"; fin; exit 1; }
[ "$(ls /workspace/avito/xfeat_f5n/*_x.npy 2>/dev/null | wc -l)" = 10 ] || { log "STOP: xfeat_f5n incomplete"; fin; exit 1; }
[ -d runs/multi_clean_tables ] || { log "STOP: tables missing"; fin; exit 1; }
free=$(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9); [ "${free:-0}" -ge 2 ] || { log "STOP: only ${free} GB free"; fin; exit 1; }
# ---- deploy the patch (md5-checked; originals kept)
m_nn=$(md5sum src/avito/nn.py | cut -c1-8); m_tr=$(md5sum scripts/train_nn.py | cut -c1-8)
if [ "$m_nn" = "$NN_NEW" ] && [ "$m_tr" = "$TR_NEW" ]; then log "patch already deployed"
elif [ "$m_nn" = "$NN_ORIG" ] && [ "$m_tr" = "$TR_ORIG" ]; then
  [ "$(md5sum < $P/nn_search.py | cut -c1-8)" = "$NN_NEW" ] && [ "$(md5sum < $P/train_nn_search.py | cut -c1-8)" = "$TR_NEW" ] || { log "STOP: staged patch md5 wrong"; fin; exit 1; }
  [ -f $P/orig_nn_$NN_ORIG.py ] || cp src/avito/nn.py $P/orig_nn_$NN_ORIG.py
  [ -f $P/orig_train_nn_$TR_ORIG.py ] || cp scripts/train_nn.py $P/orig_train_nn_$TR_ORIG.py
  [ "$(md5sum < $P/orig_nn_$NN_ORIG.py | cut -c1-8)" = "$NN_ORIG" ] && [ "$(md5sum < $P/orig_train_nn_$TR_ORIG.py | cut -c1-8)" = "$TR_ORIG" ] || { log "STOP: backup md5 wrong"; fin; exit 1; }
  cp $P/nn_search.py src/avito/nn.py && cp $P/train_nn_search.py scripts/train_nn.py
  log "patch deployed: nn $(md5sum < src/avito/nn.py | cut -c1-8), train_nn $(md5sum < scripts/train_nn.py | cut -c1-8)"
else log "STOP: unexpected code md5 nn $m_nn train_nn $m_tr"; fin; exit 1; fi
restore() { cp $P/orig_nn_$NN_ORIG.py src/avito/nn.py && cp $P/orig_train_nn_$TR_ORIG.py scripts/train_nn.py \
  && log "original code restored (nn $(md5sum < src/avito/nn.py | cut -c1-8), train_nn $(md5sum < scripts/train_nn.py | cut -c1-8))"; }
grep -q -- "--attn-embed" scripts/train_nn.py && grep -q -- "--ssl-causal" scripts/train_nn.py && grep -q -- "--holdout-randp" scripts/train_nn.py \
  || { log "STOP: code check failed"; restore; fin; exit 1; }
TRAIN=$(ls -d data/compact/train_*_* | tr '\n' ' '); ALL=$(for d in $TRAIN; do printf -- "--train %s " "$d"; done)
SPL=$(for d in $TRAIN; do printf -- "--score-split %s " "$d"; done)
KD() { echo "--amp fp16 --ema 0.999 --distill runs/$1 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 12 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states"; }
COMMON="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --mask-aux 1.0"
VN="--i2v-dir runs/multi_clean_tables --i2v-cos 64:192 --xfeat-dir /workspace/avito/xfeat_f5n --xfeat-host --stop-aux 0.3"
HD="--f5-head 64 --f5-head-in static"
HO="--holdout-randp runs/randp --holdout-thr 0.5"
run() { i=$1
  CUDA_VISIBLE_DEVICES=${GPUS[$i]} .venv/bin/python -I scripts/train_nn.py $ALL $(KD teacher16) $VN $HD $HO ${ARMS[$i]} --cross-layers 4 --hist-layers 3 --d 192 $COMMON --seed "${SEEDS[$i]}" --out "runs/${R[$i]}" > "runs/${R[$i]}.log" 2>&1; }
# ---- CUDA smoke: the attn pair on GPU 0 and the causal pair on GPU 1 at the same time (3 min each), peak memory per GPU
K16S="$(KD teacher16)"; K16S="${K16S/--eval-every 8000/--eval-every 300}"; rm -rf runs/smoke-s52-*
( nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -l 5 > runs/smoke-s52.mem ) & MON=$!
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=${GPUS[$i]} timeout 1800 .venv/bin/python -I scripts/train_nn.py --train data/compact/train_000_063 $K16S $VN $HD $HO ${ARMS[$i]} \
    --max-minutes 3 --cross-layers 4 --hist-layers 3 --d 192 $COMMON --seed 1 --out runs/smoke-s52-$i > runs/smoke-s52-$i.log 2>&1 &
done
for p in $(jobs -p); do [ "$p" = "$MON" ] || wait "$p"; done; kill $MON 2>/dev/null
for i in 0 1 2 3; do python3 -I -c "
import json, sys
j = json.load(open('runs/smoke-s52-$i/run.json')); arm = sys.argv[1]
assert j.get('distill') == 'runs/teacher16' and j.get('f5_head') == 64 and j.get('holdout_randp'), ('recipe', j.get('distill'), j.get('f5_head'))
if 'cold-adapter' in arm: assert j.get('cold_adapter') == 2 and not j.get('attn_embed') and not j.get('ssl_causal'), ('cold arm', j.get('cold_adapter'))
if 'age-mask' in arm: assert j.get('i2v_age_mask'), ('age mask', j.get('i2v_age_mask'))
if 'cold-adapter' not in arm: assert not j.get('cold_adapter'), ('unexpected adapter', j.get('cold_adapter'))
if 'attn-embed' in arm: assert j.get('attn_embed') == 8 and not j.get('ssl_causal'), ('attn arm', j.get('attn_embed'), j.get('ssl_causal'))
if 'ssl-causal' in arm: assert j.get('ssl_causal') == 1 and not j.get('attn_embed') and float(j.get('hist_mask', 1)) == 0.0, ('causal arm', j.get('ssl_causal'), j.get('hist_mask'))
print('params', j.get('parameters'))" "${ARMS[$i]}" >> runs/smoke-s52-$i.log 2>&1 || { log "STOP: smoke $i failed / wrong arm (runs/smoke-s52-$i.log)"; restore; fin; exit 1; }; done
p0=$(awk -F', ' '$1 == 0 {print $2}' runs/smoke-s52.mem | sort -n | tail -1); p1=$(awk -F', ' '$1 == 1 {print $2}' runs/smoke-s52.mem | sort -n | tail -1)
IDX="0 1 2 3"; [ "${p0:-99999}" -le 23800 ] || IDX="${IDX/0 1/0}"; [ "${p1:-99999}" -le 23800 ] || IDX="${IDX/2 3/2}"
log "smoke OK (peak GPU0 ${p0} MiB, GPU1 ${p1} MiB) -> students $(for i in $IDX; do printf '%s ' ${R[$i]}; done)"
rm -rf runs/smoke-s52-*
first=1; for i in $IDX; do [ $first = 1 ] || sleep 60; first=0; run $i & done; wait
TRAINED=(); for i in $IDX; do r=${R[$i]}
  if [ -f runs/$r/test_scores_snap.npy ]; then TRAINED+=($r); else log "WARN: $r has no test snapshot"; fi
  log "$r: $(python3 -I -c "import json; j = json.load(open('runs/$r/run.json')); print('snap_val', round(j.get('snap_val', 0), 5), 'cold_adapter', j.get('cold_adapter'), 'attn_embed', j.get('attn_embed'), 'ssl_causal', j.get('ssl_causal'), 'seed', j.get('seed'), 'holdout_feeds', j.get('holdout_feeds'))" 2>/dev/null || echo missing)"
done
score() { gpu=$1; r=$2; [ -e runs/$r-ho ] || CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -I scripts/rescore_nn.py --run runs/$r --snap-states 6 --skip-test --heldout-randp runs/randp $SPL --out runs/$r-ho > runs/$r-ho.log 2>&1; }
n=${#TRAINED[@]}; for ((k = 0; k < n; k += 2)); do score 0 ${TRAINED[$k]} & [ $((k + 1)) -lt $n ] && score 1 ${TRAINED[$((k + 1))]} & wait; done
restore   # rescoring needed the patched nn (attn_embed is part of the architecture); every run is scored now
for r in "${TRAINED[@]}"; do [ -d runs/$r-ho ] || log "WARN: no runs/$r-ho"; done
nice -n 19 env OMP_NUM_THREADS=2 .venv/bin/python -I /workspace/agents/main/export_ruler_cache.py ${TRAINED[*]} > runs/s52_export.log 2>&1 \
  && log "export done (${TRAINED[*]})" || log "export FAILED ($(tail -2 runs/s52_export.log | tr '\n' ' ' | cut -c1-160))"
log "ready for pull (${TRAINED[*]})"
t0=$(date +%s)
until [ -f runs/S52_PULLED ]; do [ $(( $(date +%s) - t0 )) -ge 5400 ] && { log "no S52_PULLED within 90 min -> release the box"; break; }; sleep 30; done
log "free $(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9) GB"
fin
