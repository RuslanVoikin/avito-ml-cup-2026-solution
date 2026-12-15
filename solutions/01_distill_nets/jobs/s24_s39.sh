#!/bin/bash
# s39-lf (2026-11-19 ~15:35 MSK; replaces s38 tonight; teacher check passed: stored term in-sample +0.0047 vs out-of-fold +0.0030 NDCG on the randomized train feeds) = LEAK-FREE KD twins of nn-401..404:
# the s29 / s36 recipe (f5n, no head, hold-out) distilled from runs/teacherT15n_cf (teacherT15n with a 5-fold out-of-fold T15n term on
# the randomized train rows; build_teacher_t15n_cf.py), same seeds -> pairs nn-441/401, 442/402, 443/403, 444/404 read on the honest ruler.
# KD-leak hypothesis after #115 (full-data F5R twins). Chains after "S37X .. rescoring done" and
# "T15CF DONE"; rescoring from R / GPUS, ruler export, then holds the box until runs/S39_PULLED (max 90 min). Markers "S39 ...".
#   copy as jobs/s24_s39.sh;  setsid -f nohup bash jobs/s24_s39.sh > runs/s24_s39.out 2>&1 < /dev/null
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "S39 $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
fin() { echo "S39 DONE" >> runs/s19_markers.log; }
R=(nn-441 nn-443 nn-442 nn-444); SEEDS=(2911 2909 2912 2910); GPUS=(0 0 1 1); TEACH=(teacherT15n_cf teacherT15n_cf teacherT15n_cf teacherT15n_cf)
PACK=/workspace/agents/ho_ruler_1116/pack; T15HO=/workspace/agents/ho_ruler_1116/t15_ho; AG=runs/agents/ho_ruler_1116
log "armed (pid $$): leak-free KD twins of nn-401..404 (teacherT15n_cf); waits for S37X rescoring done and T15CF DONE (replaces s38)"
until grep -q "^S37X .*rescoring done" runs/s19_markers.log && grep -q "^T15CF DONE" runs/s19_markers.log; do sleep 60; done
until ! pgrep -f "[s]cripts/(train|rescore)_nn.py" > /dev/null; do sleep 60; done
grep -q "^T15CF .*done" runs/s19_markers.log || { log "STOP: T15CF failed"; fin; exit 1; }
python3 -I -c "import json; r = json.load(open('runs/teacherT15n_cf/report.json')); assert all(r[c]['production_rows_unchanged'] for c in r if c.startswith('train_')), 'production rows changed'" || { log "STOP: teacherT15n_cf report check failed"; fin; exit 1; }
log "S37X rescoring done + T15CF verified; checks"
until ! pgrep -f "[s]cripts/(train|rescore)_nn.py" > /dev/null; do sleep 60; done
for r in "${R[@]}"; do [ -e runs/$r ] && { log "STOP: runs/$r already exists"; fin; exit 1; }; done
grep -q -- "--holdout-randp" scripts/train_nn.py && grep -q -- "--heldout-randp" scripts/rescore_nn.py || { log "STOP: no hold-out code"; fin; exit 1; }
[ "$(ls runs/randp/train_*_randp.npy 2>/dev/null | wc -l)" = 8 ] || { log "STOP: runs/randp incomplete"; fin; exit 1; }
for t in teacher16 teacherT15n teacherT15n_cf; do [ "$(ls runs/$t/train_*_scores.npy 2>/dev/null | wc -l)" = 8 ] || { log "STOP: runs/$t incomplete"; fin; exit 1; }; done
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
  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -I scripts/train_nn.py $ALL $(KD "$t") $VN $HO --cross-layers 4 --hist-layers 3 --d 192 $COMMON --seed "$seed" --out "runs/$out" > "runs/$out.log" 2>&1; }
# CUDA smoke (3 min, one chunk) of the s29 recipe (teacherT15n, f5n, no head)
K16S="$(KD teacherT15n_cf)"; K16S="${K16S/--eval-every 8000/--eval-every 300}"; rm -rf runs/smoke-s39
CUDA_VISIBLE_DEVICES=0 timeout 1800 .venv/bin/python -I scripts/train_nn.py --train data/compact/train_000_063 $K16S $VN $HO --max-minutes 3 --cross-layers 4 --hist-layers 3 --d 192 $COMMON --seed 1 --out runs/smoke-s39 > runs/smoke-s39.log 2>&1 \
  || { log "STOP: CUDA smoke failed (runs/smoke-s39.log)"; fin; exit 1; }
python3 -I -c "
import json; j = json.load(open('runs/smoke-s39/run.json')); m = json.load(open('$PACK/manifest.json'))['chunks']['train_000_063']
assert 'xfeat_f5n' in (j.get('xfeat_dir') or '') and j.get('distill') == 'runs/teacherT15n_cf' and not j.get('f5_head'), (j.get('distill'), j.get('f5_head'))
c = j['holdout_chunks']['train_000_063']; assert c['feeds'] == m['feeds'] == 8184 and c['sha1'] == m['sha1'], (c, m)
print('params', j.get('parameters'), 'f5_cols', j.get('f5_cols'))" >> runs/smoke-s39.log 2>&1 || { log "STOP: smoke run.json is not the planned arm"; fin; exit 1; }
log "smoke OK ($(tail -1 runs/smoke-s39.log)); starting ${R[*]} (seeds ${SEEDS[*]}, teachers ${TEACH[*]})"
rm -rf runs/smoke-s39
touch runs/RELEASE_NEXT; echo "s39 leak-free KD started $(date -u +%H:%M)" > runs/RELEASE_NEXT
for i in 0 1 2 3; do [ $i -gt 0 ] && sleep 60; run ${GPUS[$i]} ${R[$i]} ${SEEDS[$i]} ${TEACH[$i]} & done
wait
for i in 0 1 2 3; do r=${R[$i]}
  if [ ! -f runs/$r/test_scores_snap.npy ]; then log "$r has no test snapshot -> re-run alone on GPU ${GPUS[$i]}"; mv runs/$r runs/$r-fail1 2>/dev/null; mv runs/$r.log runs/$r-fail1.log 2>/dev/null
    run ${GPUS[$i]} $r ${SEEDS[$i]} ${TEACH[$i]}; fi
  log "$r: $(python3 -I -c "import json; j = json.load(open('runs/$r/run.json')); print('snap_val', round(j.get('snap_val', 0), 5), 'distill', j.get('distill'), 'f5_head', j.get('f5_head'), 'holdout_feeds', j.get('holdout_feeds'), 'seed', j.get('seed'))" 2>/dev/null || echo missing) test_snap $([ -f runs/$r/test_scores_snap.npy ] && echo yes || echo NO)"
done
score() { gpu=$1; r=$2
  [ -e runs/$r-ho ] || CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -I scripts/rescore_nn.py --run runs/$r --snap-states 6 --skip-test --heldout-randp runs/randp $SPL --out runs/$r-ho > runs/$r-ho.log 2>&1; }
score ${GPUS[0]} ${R[0]} & score ${GPUS[2]} ${R[2]} & wait
score ${GPUS[1]} ${R[1]} & score ${GPUS[3]} ${R[3]} & wait
for r in "${R[@]}"; do [ -d runs/$r-ho ] || log "WARN: no runs/$r-ho"; done
nice -n 19 env OMP_NUM_THREADS=2 .venv/bin/python -I /workspace/agents/main/export_ruler_cache.py ${R[*]} > runs/s39_export.log 2>&1 \
  && log "export done (${R[*]})" || log "export FAILED ($(tail -2 runs/s39_export.log | tr '\n' ' ' | cut -c1-160))"
log "ready for pull (${R[*]})"
t0=$(date +%s)
until [ -f runs/S39_PULLED ]; do [ $(( $(date +%s) - t0 )) -ge 5400 ] && { log "no S39_PULLED within 90 min -> release the box"; break; }; sleep 30; done
# s36: members go to the blends / the local ruler cache (export_ruler_cache.py).
log "free $(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9) GB"
fin
