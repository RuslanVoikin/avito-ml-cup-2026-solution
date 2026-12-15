#!/bin/bash
# s37 (2026-11-19 ~01:10 MSK; chained after S36 DONE) = s31 recipe x4 WITH the hold-out: f5n + f5 head (64, static) + KD teacher16 (f5-blind,
# so the head adds the f5 processing the teacher lacks), as nn-331..334 but ruler-readable. Why: the teacher16-head students (pair 292 / 294)
# transfer to test better than val says;
# val / ruler favour s29. start right after s36 (no idle GPU hours).
# nn-411..414, seeds 3101-3104, two per GPU (~8.5 h) + held-out rescoring. Markers "S37 ..."; ends with "S37 DONE".
#   copy as jobs/s24_s37.sh;  setsid -f nohup bash jobs/s24_s37.sh > runs/s24_s37.out 2>&1 < /dev/null
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "S37 $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
fin() { echo "S37 DONE" >> runs/s19_markers.log; }
R=(nn-411 nn-413 nn-412 nn-414); SEEDS=(3101 3103 3102 3104); GPUS=(0 0 1 1); TEACH=(teacher16 teacher16 teacher16 teacher16)
PACK=/workspace/agents/ho_ruler_1116/pack; T15HO=/workspace/agents/ho_ruler_1116/t15_ho; AG=runs/agents/ho_ruler_1116
log "armed (pid $$); s31 recipe x4, chained after S36 DONE"
until grep -q "^S36 DONE" runs/s19_markers.log; do sleep 60; done
log "S36 DONE seen; checks"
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
# CUDA smoke (3 min, one chunk) of the s31 recipe (teacher16, f5n, f5 head 64 static)
K16S="$(KD teacher16)"; K16S="${K16S/--eval-every 8000/--eval-every 300}"; rm -rf runs/smoke-s37
CUDA_VISIBLE_DEVICES=0 timeout 1800 .venv/bin/python -I scripts/train_nn.py --train data/compact/train_000_063 $K16S $VN $HD $HO --max-minutes 3 --cross-layers 4 --hist-layers 3 --d 192 $COMMON --seed 1 --out runs/smoke-s37 > runs/smoke-s37.log 2>&1 \
  || { log "STOP: CUDA smoke failed (runs/smoke-s37.log)"; fin; exit 1; }
python3 -I -c "
import json; j = json.load(open('runs/smoke-s37/run.json')); m = json.load(open('$PACK/manifest.json'))['chunks']['train_000_063']
assert 'xfeat_f5n' in (j.get('xfeat_dir') or '') and j.get('distill') == 'runs/teacher16' and j.get('f5_head') == 64, (j.get('distill'), j.get('f5_head'))
c = j['holdout_chunks']['train_000_063']; assert c['feeds'] == m['feeds'] == 8184 and c['sha1'] == m['sha1'], (c, m)
print('params', j.get('parameters'), 'f5_cols', j.get('f5_cols'))" >> runs/smoke-s37.log 2>&1 || { log "STOP: smoke run.json is not the planned arm"; fin; exit 1; }
log "smoke OK ($(tail -1 runs/smoke-s37.log)); starting ${R[*]} (seeds ${SEEDS[*]}, teachers ${TEACH[*]})"
rm -rf runs/smoke-s37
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
# s36: members go to the blends / the local ruler cache (export_ruler_cache.py).
log "free $(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9) GB"
fin
