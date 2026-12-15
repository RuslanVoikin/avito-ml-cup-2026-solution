#!/bin/bash
# s44 ARMED 2026-11-21 00:30 MSK: FULL-DATA F5R on a LEAK-FREE teacher.
# Why: replacing the hold-out leaky-teacher F5N students by full-data students on the leak-free teacherT15n_cf
# is the best supported upgrade we have. The F5R family (311 / 313: hold-out, leaky teacherT15)
# never got it; full-data F5R on the LEAKY teacher failed (#115). Step 1 (box CPU, ~15–30 min): build runs/teacherT15_cf with
# /workspace/d15t/build_teacher_t15_cf.py (K = 5 out-of-fold T15s term on the randomized train rows; production rows unchanged).
# Step 2: the 311 recipe (f5r, no head, KD softmax 2.0) on FULL data with --distill runs/teacherT15_cf: nn-481 (seed 2101 = twin of 311),
# nn-482 (2102 = twin of 313), nn-483 / nn-484 (new seeds 2931 / 2932). Not ruler-readable (full data) → val snapshots only.
# Expected: X1-type blend with the F5R slot on these students: +0.0001…0.0004 if F5R gains like F5N did; cost ≈ 9 h ≈ $11–12.
#   copy as jobs/s24_s44.sh on the box;  setsid -f nohup bash jobs/s24_s44.sh > runs/s24_s44.out 2>&1 < /dev/null
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "S44 $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
fin() { echo "S44 DONE" >> runs/s19_markers.log; }
R=(nn-481 nn-483 nn-482 nn-484); SEEDS=(2101 2931 2102 2932); GPUS=(0 0 1 1); TEACH=(teacherT15_cf teacherT15_cf teacherT15_cf teacherT15_cf)
log "armed (pid $$): leak-free F5R on full data (teacherT15_cf built first, no hold-out), seeds 2101 / 2931 / 2102 / 2932"
until ! pgrep -f "[s]cripts/(train|rescore)_nn.py" > /dev/null; do sleep 60; done
if [ ! -f runs/teacherT15_cf/report.json ]; then
  [ -f /workspace/d15t/build_teacher_t15_cf.py ] || { log "STOP: /workspace/d15t/build_teacher_t15_cf.py missing"; fin; exit 1; }
  log "building runs/teacherT15_cf (box CPU)"
  nice -n 19 env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=16 .venv/bin/python -I /workspace/d15t/build_teacher_t15_cf.py --k 5 --threads 16 > runs/t15scf.log 2>&1 \
    || { log "STOP: teacher build failed ($(tail -2 runs/t15scf.log | tr '\n' ' ' | cut -c1-200))"; fin; exit 1; }
fi
python3 -I -c "import json; r = json.load(open('runs/teacherT15_cf/report.json')); assert all(r[c]['production_rows_unchanged'] for c in r if c.startswith('train_')), 'production rows changed'; print(r['ndcg_randomized'])" > runs/t15scf_check.txt 2>&1 \
  || { log "STOP: teacherT15_cf report check failed ($(tail -1 runs/t15scf_check.txt | cut -c1-200))"; fin; exit 1; }
[ "$(ls runs/teacherT15_cf/train_*_scores.npy 2>/dev/null | wc -l)" = 8 ] || { log "STOP: teacherT15_cf incomplete"; fin; exit 1; }
log "teacherT15_cf OK ($(tail -1 runs/t15scf_check.txt | cut -c1-200))"
for r in "${R[@]}"; do [ -e runs/$r ] && { log "STOP: runs/$r already exists"; fin; exit 1; }; done
for t in teacher16 teacherT15_cf; do [ "$(ls runs/$t/train_*_scores.npy 2>/dev/null | wc -l)" = 8 ] || { log "STOP: runs/$t incomplete"; fin; exit 1; }; done
[ "$(ls /workspace/avito/xfeat_f5r/*_x.npy 2>/dev/null | wc -l)" = 10 ] || { log "STOP: xfeat_f5r incomplete"; fin; exit 1; }
[ -d runs/multi_clean_tables ] || { log "STOP: tables missing"; fin; exit 1; }
free=$(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9)
[ "${free:-0}" -ge 2 ] || { log "STOP: only ${free} GB free"; fin; exit 1; }
TRAIN=$(ls -d data/compact/train_*_* | tr '\n' ' '); ALL=$(for d in $TRAIN; do printf -- "--train %s " "$d"; done)
KD() { echo "--amp fp16 --ema 0.999 --distill runs/$1 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 12 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states"; }
COMMON="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --hist-mask 0.15 --mask-aux 1.0"
VN="--i2v-dir runs/multi_clean_tables --i2v-cos 64:192 --xfeat-dir /workspace/avito/xfeat_f5r --xfeat-host --stop-aux 0.3"
run() { gpu=$1; out=$2; seed=$3; t=$4
  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -I scripts/train_nn.py $ALL $(KD "$t") $VN --cross-layers 4 --hist-layers 3 --d 192 $COMMON --seed "$seed" --out "runs/$out" > "runs/$out.log" 2>&1; }
# CUDA smoke (3 min, one chunk): the planned arm = teacherT15_cf, f5r, no head, NO hold-out
K16S="$(KD teacherT15_cf)"; K16S="${K16S/--eval-every 8000/--eval-every 300}"; rm -rf runs/smoke-s44
CUDA_VISIBLE_DEVICES=0 timeout 1800 .venv/bin/python -I scripts/train_nn.py --train data/compact/train_000_063 $K16S $VN --max-minutes 3 --cross-layers 4 --hist-layers 3 --d 192 $COMMON --seed 1 --out runs/smoke-s44 > runs/smoke-s44.log 2>&1 \
  || { log "STOP: CUDA smoke failed (runs/smoke-s44.log)"; fin; exit 1; }
python3 -I -c "
import json; j = json.load(open('runs/smoke-s44/run.json'))
assert 'xfeat_f5r' in (j.get('xfeat_dir') or '') and j.get('distill') == 'runs/teacherT15_cf' and not j.get('f5_head'), (j.get('distill'), j.get('f5_head'))
assert not j.get('holdout_randp') and not j.get('holdout_feeds'), ('hold-out is on', j.get('holdout_randp'), j.get('holdout_feeds'))
print('params', j.get('parameters'), 'f5_cols', j.get('f5_cols'))" >> runs/smoke-s44.log 2>&1 || { log "STOP: smoke run.json is not the planned arm"; fin; exit 1; }
log "smoke OK ($(tail -1 runs/smoke-s44.log)); starting ${R[*]} (seeds ${SEEDS[*]}, teachers ${TEACH[*]})"
rm -rf runs/smoke-s44
for i in 0 1 2 3; do [ $i -gt 0 ] && sleep 60; run ${GPUS[$i]} ${R[$i]} ${SEEDS[$i]} ${TEACH[$i]} & done
wait
for i in 0 1 2 3; do r=${R[$i]}
  if [ ! -f runs/$r/test_scores_snap.npy ]; then log "$r has no test snapshot -> re-run alone on GPU ${GPUS[$i]}"; mv runs/$r runs/$r-fail1 2>/dev/null; mv runs/$r.log runs/$r-fail1.log 2>/dev/null
    run ${GPUS[$i]} $r ${SEEDS[$i]} ${TEACH[$i]}; fi
  log "$r: $(python3 -I -c "import json; j = json.load(open('runs/$r/run.json')); print('snap_val', round(j.get('snap_val', 0), 5), 'distill', j.get('distill'), 'f5_head', j.get('f5_head'), 'holdout_feeds', j.get('holdout_feeds'), 'seed', j.get('seed'))" 2>&1 | tail -1)"
done
log "ready for pull (${R[*]})"
t0=$(date +%s)
until [ -f runs/S44_PULLED ]; do [ $(( $(date +%s) - t0 )) -ge 5400 ] && { log "no S44_PULLED within 90 min -> release the box"; break; }; sleep 30; done
log "free $(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9) GB"
fin
