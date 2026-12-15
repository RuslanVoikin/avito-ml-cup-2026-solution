#!/bin/bash
# s35 CONDITIONAL (2026-11-18 ~11:25 MSK). It trains ONLY if the flag file runs/RELEASE_S35 appears on the box
# within 40 min after "S34X DONE";
# otherwise it exits and the finalizer stops the box as planned (no idle GPU hours).
# Why: the family model (runs/agents/main/family_attr_1118.py, influence-checked) prefers the
# f5n + head family (s31) to plain f5n. More f5n + head students raise that share without shrinking k.
#   nn-401 / nn-402 = s31 recipe (f5n + head, KD teacher16) WITH the hold-out, seeds 2101 / 2102 (seed twins of nn-381 / 382 -> the
#                     teacher16-vs-teacherT15n read under f5n + head on the ruler)
#   nn-403 / nn-404 = s33-C recipe (f5n + head, KD teacherT15n, hold-out), new seeds 2905 / 2906 (more of the family)
# Two per GPU, ≈ 8.5 h + held-out scoring ≈ 30 min → ≈ $11. Markers "S35 ..."; ends with "S35 DONE".
# Copy to the box as jobs/s24_s35.sh.   setsid -f nohup bash jobs/s24_s35.sh > runs/s24_s35.out 2>&1 < /dev/null
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "S35 $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
fin() { echo "S35 DONE" >> runs/s19_markers.log; }
R=(nn-401 nn-403 nn-402 nn-404); SEEDS=(2101 2905 2102 2906); GPUS=(0 0 1 1); TEACH=(teacher16 teacherT15n teacher16 teacherT15n)
PACK=/workspace/agents/ho_ruler_1116/pack; T15HO=/workspace/agents/ho_ruler_1116/t15_ho; AG=runs/agents/ho_ruler_1116
log "armed (pid $$); waiting for S34X DONE, then up to 40 min for runs/RELEASE_S35"
until grep -q "^S34X DONE" runs/s19_markers.log; do sleep 60; done
t0=$(date +%s)
until [ -f runs/RELEASE_S35 ]; do
  [ $(( $(date +%s) - t0 )) -ge 2400 ] && { log "no RELEASE_S35 within 40 min -> not run (box stops as planned)"; fin; exit 0; }
  sleep 30
done
log "RELEASE_S35 found ($(head -c 120 runs/RELEASE_S35)); checks"
until ! pgrep -f "[s]cripts/(train|rescore)_nn.py" > /dev/null; do sleep 60; done
for r in "${R[@]}"; do [ -e runs/$r ] && { log "STOP: runs/$r already exists"; fin; exit 1; }; done
grep -q -- "--holdout-randp" scripts/train_nn.py && grep -q -- "--heldout-randp" scripts/rescore_nn.py || { log "STOP: no hold-out code"; fin; exit 1; }
[ "$(ls runs/randp/train_*_randp.npy 2>/dev/null | wc -l)" = 8 ] || { log "STOP: runs/randp incomplete"; fin; exit 1; }
for t in teacher16 teacherT15n; do [ "$(ls runs/$t/train_*_scores.npy 2>/dev/null | wc -l)" = 8 ] || { log "STOP: runs/$t incomplete"; fin; exit 1; }; done
[ "$(ls /workspace/avito/xfeat_f5n/*_x.npy 2>/dev/null | wc -l)" = 10 ] || { log "STOP: xfeat_f5n incomplete"; fin; exit 1; }
[ -d runs/multi_clean_tables ] && [ -f "$PACK/manifest.json" ] || { log "STOP: tables / pack missing"; fin; exit 1; }
free=$(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9)
[ "${free:-0}" -ge 2 ] || { log "STOP: only ${free} GB free"; fin; exit 1; }
TRAIN=$(ls -d data/compact/train_*_* | tr '\n' ' '); ALL=$(for d in $TRAIN; do printf -- "--train %s " "$d"; done)
SPL=$(for d in $TRAIN; do printf -- "--score-split %s " "$d"; done)
KD() { echo "--amp fp16 --ema 0.999 --distill runs/$1 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 12 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states"; }
COMMON="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --hist-mask 0.15 --mask-aux 1.0"
VN="--i2v-dir runs/multi_clean_tables --i2v-cos 64:192 --xfeat-dir /workspace/avito/xfeat_f5n --xfeat-host --stop-aux 0.3"
HD="--f5-head 64 --f5-head-in static"
HO="--holdout-randp runs/randp --holdout-thr 0.5"
run() { gpu=$1; out=$2; seed=$3; t=$4
  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -I scripts/train_nn.py $ALL $(KD "$t") $VN $HD $HO --cross-layers 4 --hist-layers 3 --d 192 $COMMON --seed "$seed" --out "runs/$out" > "runs/$out.log" 2>&1; }
# CUDA smoke (3 min, one chunk) of the teacher16 arm (the T15n arm = s33-C, smoke-tested on 11-18)
K16S="$(KD teacher16)"; K16S="${K16S/--eval-every 8000/--eval-every 300}"; rm -rf runs/smoke-s35
CUDA_VISIBLE_DEVICES=0 timeout 1800 .venv/bin/python -I scripts/train_nn.py --train data/compact/train_000_063 $K16S $VN $HD $HO --max-minutes 3 --cross-layers 4 --hist-layers 3 --d 192 $COMMON --seed 1 --out runs/smoke-s35 > runs/smoke-s35.log 2>&1 \
  || { log "STOP: CUDA smoke failed (runs/smoke-s35.log)"; fin; exit 1; }
python3 -I -c "
import json; j = json.load(open('runs/smoke-s35/run.json')); m = json.load(open('$PACK/manifest.json'))['chunks']['train_000_063']
assert 'xfeat_f5n' in (j.get('xfeat_dir') or '') and j.get('distill') == 'runs/teacher16' and j.get('f5_head') == 64, (j.get('distill'), j.get('f5_head'))
c = j['holdout_chunks']['train_000_063']; assert c['feeds'] == m['feeds'] == 8184 and c['sha1'] == m['sha1'], (c, m)
print('params', j.get('parameters'), 'f5_cols', j.get('f5_cols'))" >> runs/smoke-s35.log 2>&1 || { log "STOP: smoke run.json is not the planned arm"; fin; exit 1; }
log "smoke OK ($(tail -1 runs/smoke-s35.log)); starting ${R[*]} (seeds ${SEEDS[*]}, teachers ${TEACH[*]})"
rm -rf runs/smoke-s35
for i in 0 1 2 3; do [ $i -gt 0 ] && sleep 60; run ${GPUS[$i]} ${R[$i]} ${SEEDS[$i]} ${TEACH[$i]} & done
wait
for i in 0 1 2 3; do r=${R[$i]}
  if [ ! -f runs/$r/test_scores_snap.npy ]; then log "$r has no test snapshot -> re-run alone on GPU ${GPUS[$i]}"; mv runs/$r runs/$r-fail1 2>/dev/null; mv runs/$r.log runs/$r-fail1.log 2>/dev/null
    run ${GPUS[$i]} $r ${SEEDS[$i]} ${TEACH[$i]}; fi
  log "$r: $(python3 -I -c "import json; j = json.load(open('runs/$r/run.json')); print('snap_val', round(j.get('snap_val', 0), 5), 'distill', j.get('distill'), 'f5_head', j.get('f5_head'), 'holdout_feeds', j.get('holdout_feeds'), 'seed', j.get('seed'))" 2>/dev/null || echo missing) test_snap $([ -f runs/$r/test_scores_snap.npy ] && echo yes || echo NO)"
done
score() { gpu=$1; r=$2
  [ -e runs/$r-ho ] || CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -I scripts/rescore_nn.py --run runs/$r --snap-states 6 --skip-test --heldout-randp runs/randp $SPL --out runs/$r-ho > runs/$r-ho.log 2>&1; }
score 0 nn-401 & score 1 nn-402 & wait
score 0 nn-403 & score 1 nn-404 & wait
# PRE-REGISTERED (11-18 ~11:25 MSK): teacher16 vs teacherT15n under f5n + head = (nn-381 -> nn-401), (nn-382 -> nn-402), FAIR T15n on the
# ruler: supported iff pooled log-rank t >= 2 and NDCG >= 0; rejected iff t <= -2; otherwise no evidence. Blend use is decided on public.
RO="nice -n 19 env OMP_NUM_THREADS=2 .venv/bin/python -I $AG/ho_readout.py --pack $PACK --pair runs/nn-381-ho,runs/nn-401-ho --pair runs/nn-382-ho,runs/nn-402-ho --require-clean"
$RO --name s35-t16-vs-t15n-fair --term T15n --terms $T15HO --beta-ref $PACK/teacher16 --json runs/s35_ho_fair.json > runs/s35_ho_fair.txt 2>&1
.venv/bin/python -I runs/proposals/r25_pair_readout.py data/compact/val --name s35-t16 --pair runs/nn-381/val_scores_snap.npy,runs/nn-401/val_scores_snap.npy \
  --pair runs/nn-382/val_scores_snap.npy,runs/nn-402/val_scores_snap.npy > runs/s35_val.txt 2>&1
log "read-outs: FAIR $(grep -i verdict runs/s35_ho_fair.txt | tail -1 | cut -c1-110) | val $(grep -i verdict runs/s35_val.txt | tail -1 | cut -c1-80)"
log "free $(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9) GB"
fin
