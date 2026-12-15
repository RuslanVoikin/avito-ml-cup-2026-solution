#!/bin/bash
# DRAFT s33-C v2 (2026-11-17 ~21:45 MSK; NOT launched; only if the s31
# direction is not exhausted: S3p against N1, S4p against #95, runs/agents/main/read_1118.py).
# Four students that combine the two f5 channels never trained together — f5n columns (xfeat_f5n) + f5 head outside KD
# (--f5-head 64 --f5-head-in static; twin pairs: head +0.00048 / +0.00103 on val) + KD from teacherT15n (the teacher of the best
# single nn-314 0.40015) — trained WITH the s29 hold-out (--holdout-randp runs/randp --holdout-thr 0.5; twin evidence: hold-out cost
# ≈ 0, −0.0005 ± 0.0006) so that they are readable on the honest held-out ruler (66,475 test-faithful feeds, log-rank 1.8x sharper
# than val):
#   nn-381 = nn-312 recipe + head, seed 2101 (seed twin of nn-312)   |  nn-382 = nn-314 recipe + head, seed 2102 (twin of nn-314)
#   nn-383 / nn-384 = same arm, new seeds 2803 / 2804 (blend diversity)
# → a clean "f5 head under teacherT15n" test on the ruler in the production FAIR form (with the T15 terms), plus 4 members.
# Code on the box: scripts/train_nn.py 85b890df + rescore_nn.py 2faf5bc6 (ho_ruler.patch applied), src/avito/nn.py 3dca47ad.
# Two per GPU (s31 pairs peaked 23.3 GB), ≈ 8.5 h + held-out scoring ≈ 30 min → ≈ $11.
# Chains after "^S32 DONE". Copy to the box as jobs/s24_s33c.sh (prefix s24_ keeps the finalizer alive). Markers "S33C ...";
# ends with "S33C DONE" (also on every STOP).
#   setsid -f nohup bash jobs/s24_s33c.sh > runs/s24_s33c.out 2>&1 < /dev/null
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "S33C $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
fin() { echo "S33C DONE" >> runs/s19_markers.log; }
R=(nn-381 nn-382 nn-383 nn-384); SEEDS=(2101 2102 2803 2804); GPUS=(0 1 0 1)
PACK=/workspace/agents/ho_ruler_1116/pack; T15HO=/workspace/agents/ho_ruler_1116/t15_ho; AG=runs/agents/ho_ruler_1116
log "armed (pid $$); waiting for S32 DONE"
until grep -q "^S32 DONE" runs/s19_markers.log; do sleep 60; done
until ! pgrep -f "[s]cripts/(train|rescore)_nn.py" > /dev/null; do sleep 60; done
for r in "${R[@]}"; do [ -e runs/$r ] && { log "STOP: runs/$r already exists"; fin; exit 1; }; done
grep -q -- "--holdout-randp" scripts/train_nn.py && grep -q -- "--heldout-randp" scripts/rescore_nn.py || { log "STOP: no hold-out code"; fin; exit 1; }
[ "$(ls runs/randp/train_*_randp.npy 2>/dev/null | wc -l)" = 8 ] || { log "STOP: runs/randp incomplete"; fin; exit 1; }
[ "$(ls runs/teacherT15n/train_*_scores.npy 2>/dev/null | wc -l)" = 8 ] || { log "STOP: runs/teacherT15n incomplete"; fin; exit 1; }
[ "$(ls /workspace/avito/xfeat_f5n/*_x.npy 2>/dev/null | wc -l)" = 10 ] || { log "STOP: xfeat_f5n incomplete"; fin; exit 1; }
[ -d runs/multi_clean_tables ] && [ -f "$PACK/manifest.json" ] && [ -d runs/nn-312-ho ] && [ -d runs/nn-314-ho ] || { log "STOP: tables / pack / twin -ho dirs missing"; fin; exit 1; }
free=$(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9)
[ "${free:-0}" -ge 3 ] || { log "STOP: only ${free} GB free"; fin; exit 1; }
TRAIN=$(ls -d data/compact/train_*_* | tr '\n' ' '); ALL=$(for d in $TRAIN; do printf -- "--train %s " "$d"; done)
SPL=$(for d in $TRAIN; do printf -- "--score-split %s " "$d"; done)
# exactly s29's N arm (nn-312 / 314) + the head
KTN="--amp fp16 --ema 0.999 --distill runs/teacherT15n --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 12 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states"
COMMON="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --hist-mask 0.15 --mask-aux 1.0"
VN="--i2v-dir runs/multi_clean_tables --i2v-cos 64:192 --xfeat-dir /workspace/avito/xfeat_f5n --xfeat-host --stop-aux 0.3"
HO="--holdout-randp runs/randp --holdout-thr 0.5"
HD="--f5-head 64 --f5-head-in static"
run() { gpu=$1; out=$2; seed=$3
  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -I scripts/train_nn.py $ALL $KTN $VN $HD $HO --cross-layers 4 --hist-layers 3 --d 192 $COMMON --seed "$seed" --out "runs/$out" > "runs/$out.log" 2>&1; }
# CUDA smoke (3 min, one chunk): teacherT15n + f5n + head + hold-out; the chunk's held-out count / sha1 must match the pack
KS="${KTN/--eval-every 8000/--eval-every 300}"; rm -rf runs/smoke-s33c
CUDA_VISIBLE_DEVICES=0 timeout 1800 .venv/bin/python -I scripts/train_nn.py --train data/compact/train_000_063 $KS $VN $HD $HO --max-minutes 3 --cross-layers 4 --hist-layers 3 --d 192 $COMMON --seed 1 --out runs/smoke-s33c > runs/smoke-s33c.log 2>&1 \
  || { log "STOP: CUDA smoke failed (runs/smoke-s33c.log)"; fin; exit 1; }
python3 -I -c "
import json; j = json.load(open('runs/smoke-s33c/run.json')); m = json.load(open('$PACK/manifest.json'))['chunks']['train_000_063']
assert 'xfeat_f5n' in (j.get('xfeat_dir') or '') and j.get('distill') == 'runs/teacherT15n' and j.get('f5_head') == 64, (j.get('distill'), j.get('f5_head'))
c = j['holdout_chunks']['train_000_063']; assert c['feeds'] == m['feeds'] == 8184 and c['sha1'] == m['sha1'], (c, m)
print('params', j.get('parameters'), 'f5_cols', j.get('f5_cols'))" >> runs/smoke-s33c.log 2>&1 || { log "STOP: smoke run.json is not the planned arm"; fin; exit 1; }
log "smoke OK ($(tail -1 runs/smoke-s33c.log)); starting ${R[*]} (seeds ${SEEDS[*]})"
rm -rf runs/smoke-s33c
for i in 0 1 2 3; do [ $i -gt 0 ] && sleep 60; run ${GPUS[$i]} ${R[$i]} ${SEEDS[$i]} & done
wait
for r in "${R[@]}"; do
  log "$r: $(python3 -I -c "import json; j = json.load(open('runs/$r/run.json')); print('snap_val', round(j.get('snap_val', 0), 5), 'f5_head', j.get('f5_head'), 'holdout_feeds', j.get('holdout_feeds'), 'seed', j.get('seed'))" 2>/dev/null || echo missing) test_snap $([ -f runs/$r/test_scores_snap.npy ] && echo yes || echo NO)"
done
# held-out scoring (snapshot average of the last 6 states, only the 66,475 held-out feeds), as s29
score() { gpu=$1; r=$2
  [ -e runs/$r-ho ] || CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -I scripts/rescore_nn.py --run runs/$r --snap-states 6 --skip-test --heldout-randp runs/randp $SPL --out runs/$r-ho > runs/$r-ho.log 2>&1; }
score 0 nn-381 & score 1 nn-382 & wait
score 0 nn-383 & score 1 nn-384 & wait
for r in "${R[@]}"; do [ "$(ls runs/$r-ho/train_*_ho_scores.npy 2>/dev/null | wc -l)" = 8 ] || log "WARN: runs/$r-ho incomplete"; done
# PRE-REGISTERED read-outs (written 11-17, before any s33 number): head under teacherT15n = (nn-312 -> nn-381), (nn-314 -> nn-382).
# Decision form = FAIR T15n on the ruler (production-like, with the T15 terms): supported iff pooled log-rank t >= 2 and NDCG >= 0;
# rejected iff t <= -2; otherwise no evidence. RAW and val (r25) are diagnostics.
RO="nice -n 19 env OMP_NUM_THREADS=2 .venv/bin/python -I $AG/ho_readout.py --pack $PACK --pair runs/nn-312-ho,runs/nn-381-ho --pair runs/nn-314-ho,runs/nn-382-ho --require-clean"
$RO --name s33c-head-raw > runs/s33c_ho_raw.txt 2>&1
$RO --name s33c-head-fair-T15n --term T15n --terms $T15HO --beta-ref $PACK/teacher16 --json runs/s33c_ho_fair_T15n.json > runs/s33c_ho_fair_T15n.txt 2>&1
.venv/bin/python -I runs/proposals/r25_pair_readout.py data/compact/val --name s33c-head --pair runs/nn-312/val_scores_snap.npy,runs/nn-381/val_scores_snap.npy \
  --pair runs/nn-314/val_scores_snap.npy,runs/nn-382/val_scores_snap.npy > runs/s33c_val_readout.txt 2>&1
log "read-outs: FAIR $(grep -i verdict runs/s33c_ho_fair_T15n.txt | tail -1 | cut -c1-120) | RAW $(grep -i verdict runs/s33c_ho_raw.txt | tail -1 | cut -c1-80) | val $(grep -i verdict runs/s33c_val_readout.txt | tail -1 | cut -c1-80)"
log "free $(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9) GB"
fin
