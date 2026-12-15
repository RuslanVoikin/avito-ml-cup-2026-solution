#!/bin/bash
# s40-lff ARMED (2026-11-19 ~20:30 MSK).
# Gate: waits for runs/GO_S40 (start) or runs/NO_S40 (exit) written by the local gate jobs/local/n95_s40_gate_1120.sh after the
# s39 ruler verdict (GO iff family-level AE - H log-rank t > -2 on all AND test-cov); no file by 02:00 UTC 11-20 -> exit without training.
# Below: the draft text (md5 0f9ef20e) unchanged except this header and the gate block.
# s40-lff DRAFT (2026-11-19 ~19:10 MSK; NOT ARMED — needs the s39 ruler verdict "supported") = the
# leak-free F5N family on FULL data: the s39 recipe (f5n, no head, KD from runs/teacherT15n_cf) WITHOUT the hold-out, same seeds
# as s39 -> nn-451/441, 452/442, 453/443, 454/444 (val pairs: full vs hold-out under the leak-free teacher = D_cf).
# Why full data: D = −0.00049 (hold-out S31 vs full-data S31 on val, 11-19); with the leak-free teacher the "more leaked feeds" risk
# of full-data training is gone. Not ruler-readable (trained on the ruler feeds) -> no rescoring / export; snapshots only.
# Expected: replaces nn-401..404 (or 441..444) in the F5N slots of the blend; value ≈ hold-out cost × F5N share (+0.0001…0.0002)
# on top of whatever s39 shows. Cost ≈ one GPU night (≈ 7.5 h on 2 GPUs, ≈ $11).
#   copy as jobs/s24_s40.sh on the box;  setsid -f nohup bash jobs/s24_s40.sh > runs/s24_s40.out 2>&1 < /dev/null
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "S40 $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
fin() { echo "S40 DONE" >> runs/s19_markers.log; }
R=(nn-451 nn-453 nn-452 nn-454); SEEDS=(2911 2909 2912 2910); GPUS=(0 0 1 1); TEACH=(teacherT15n_cf teacherT15n_cf teacherT15n_cf teacherT15n_cf)
log "armed (pid $$): leak-free F5N on full data (teacherT15n_cf, no hold-out), seeds of s39"
GO_END=$(date -d "2026-11-20 02:00 UTC" +%s)
until [ -f runs/GO_S40 ] || [ -f runs/NO_S40 ]; do
  [ "$(date +%s)" -ge "$GO_END" ] && { log "STOP: no GO_S40 / NO_S40 by 02:00 UTC"; fin; exit 0; }
  sleep 60
done
[ -f runs/NO_S40 ] && { log "STOP: NO_S40 ($(head -c 200 runs/NO_S40 2>/dev/null))"; fin; exit 0; }
log "GO_S40 ($(head -c 200 runs/GO_S40 2>/dev/null))"
until ! pgrep -f "[s]cripts/(train|rescore)_nn.py" > /dev/null; do sleep 60; done
python3 -I -c "import json; r = json.load(open('runs/teacherT15n_cf/report.json')); assert all(r[c]['production_rows_unchanged'] for c in r if c.startswith('train_')), 'production rows changed'" || { log "STOP: teacherT15n_cf report check failed"; fin; exit 1; }
for r in "${R[@]}"; do [ -e runs/$r ] && { log "STOP: runs/$r already exists"; fin; exit 1; }; done
for t in teacher16 teacherT15n_cf; do [ "$(ls runs/$t/train_*_scores.npy 2>/dev/null | wc -l)" = 8 ] || { log "STOP: runs/$t incomplete"; fin; exit 1; }; done
[ "$(ls /workspace/avito/xfeat_f5n/*_x.npy 2>/dev/null | wc -l)" = 10 ] || { log "STOP: xfeat_f5n incomplete"; fin; exit 1; }
[ -d runs/multi_clean_tables ] || { log "STOP: tables missing"; fin; exit 1; }
free=$(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9)
[ "${free:-0}" -ge 2 ] || { log "STOP: only ${free} GB free"; fin; exit 1; }
TRAIN=$(ls -d data/compact/train_*_* | tr '\n' ' '); ALL=$(for d in $TRAIN; do printf -- "--train %s " "$d"; done)
KD() { echo "--amp fp16 --ema 0.999 --distill runs/$1 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 12 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states"; }
COMMON="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --hist-mask 0.15 --mask-aux 1.0"
VN="--i2v-dir runs/multi_clean_tables --i2v-cos 64:192 --xfeat-dir /workspace/avito/xfeat_f5n --xfeat-host --stop-aux 0.3"
run() { gpu=$1; out=$2; seed=$3; t=$4
  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -I scripts/train_nn.py $ALL $(KD "$t") $VN --cross-layers 4 --hist-layers 3 --d 192 $COMMON --seed "$seed" --out "runs/$out" > "runs/$out.log" 2>&1; }
# CUDA smoke (3 min, one chunk): the planned arm = teacherT15n_cf, f5n, no head, NO hold-out
K16S="$(KD teacherT15n_cf)"; K16S="${K16S/--eval-every 8000/--eval-every 300}"; rm -rf runs/smoke-s40
CUDA_VISIBLE_DEVICES=0 timeout 1800 .venv/bin/python -I scripts/train_nn.py --train data/compact/train_000_063 $K16S $VN --max-minutes 3 --cross-layers 4 --hist-layers 3 --d 192 $COMMON --seed 1 --out runs/smoke-s40 > runs/smoke-s40.log 2>&1 \
  || { log "STOP: CUDA smoke failed (runs/smoke-s40.log)"; fin; exit 1; }
python3 -I -c "
import json; j = json.load(open('runs/smoke-s40/run.json'))
assert 'xfeat_f5n' in (j.get('xfeat_dir') or '') and j.get('distill') == 'runs/teacherT15n_cf' and not j.get('f5_head'), (j.get('distill'), j.get('f5_head'))
assert not j.get('holdout_randp') and not j.get('holdout_feeds'), ('hold-out is on', j.get('holdout_randp'), j.get('holdout_feeds'))
print('params', j.get('parameters'), 'f5_cols', j.get('f5_cols'))" >> runs/smoke-s40.log 2>&1 || { log "STOP: smoke run.json is not the planned arm"; fin; exit 1; }
log "smoke OK ($(tail -1 runs/smoke-s40.log)); starting ${R[*]} (seeds ${SEEDS[*]}, teachers ${TEACH[*]})"
rm -rf runs/smoke-s40
for i in 0 1 2 3; do [ $i -gt 0 ] && sleep 60; run ${GPUS[$i]} ${R[$i]} ${SEEDS[$i]} ${TEACH[$i]} & done
wait
for i in 0 1 2 3; do r=${R[$i]}
  if [ ! -f runs/$r/test_scores_snap.npy ]; then log "$r has no test snapshot -> re-run alone on GPU ${GPUS[$i]}"; mv runs/$r runs/$r-fail1 2>/dev/null; mv runs/$r.log runs/$r-fail1.log 2>/dev/null
    run ${GPUS[$i]} $r ${SEEDS[$i]} ${TEACH[$i]}; fi
  log "$r: $(python3 -I -c "import json; j = json.load(open('runs/$r/run.json')); print('snap_val', round(j.get('snap_val', 0), 5), 'distill', j.get('distill'), 'f5_head', j.get('f5_head'), 'holdout_feeds', j.get('holdout_feeds'), 'seed', j.get('seed'))" 2>&1 | tail -1)"
done
log "ready for pull (${R[*]})"
t0=$(date +%s)
until [ -f runs/S40_PULLED ]; do [ $(( $(date +%s) - t0 )) -ge 5400 ] && { log "no S40_PULLED within 90 min -> release the box"; break; }; sleep 30; done
log "free $(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9) GB"
fin
