#!/bin/bash
# s34 v2 = ONLY nn-393 / nn-394 (2026-11-18 ~15:07 MSK). Public is taken as
# representative of the whole test, so the content-dose question is answered by public and the clean twins nn-391 / 392 are dropped.
# One student per GPU (GPU 0: nn-393, GPU 1: nn-394) -> faster; teacher read kept; composition read moved to the local ruler.
# Original v1 header follows.
# s34 (2026-11-18 ~08:25 MSK).
# Why: public = weekend only (Sat 70 % / Sun 30 %), private = Mon 38 % / Tue 38 % / Sun 24 %, val = Tue / Thu. The f5-only
# composition does not win on weekday val. The final is scored on private
# only, so the content dose must be read where weekdays exist and f5 is test-faithful: the held-out ruler (all weekdays, 4-day
# blocks). B3 itself (multi_tables) leaks on train feeds, so it cannot be read there -> CLEAN B3 twins trained with the hold-out.
#   nn-391 / nn-392 = B3 recipe (teacher15 KD, no f5 columns, no stop-aux, no i2v-cos) on runs/multi_clean_tables + hold-out,
#                     seeds 2101 / 2102 (f5-blind members for the composition / dose read)
#   nn-393 / nn-394 = s33-C recipe (f5n + head + hold-out) with KD from teacher15 instead of teacherT15n, seeds 2101 / 2102
#                     (seed twins of nn-381 / nn-382: the teacher read; a third teacher = blend diversity)
# Two per GPU (GPU 0: 391 + 393, GPU 1: 392 + 394), ≈ 8.5–9 h + held-out scoring ≈ 30 min + read-outs ≈ 20 min → ≈ $11–12.
# Code on the box: train_nn.py / rescore_nn.py with the hold-out patch (as s33-C). Chains after "^S33C DONE".
# Copy to the box as jobs/s24_s34.sh (prefix s24_ keeps the finalizer alive). Markers "S34 ..."; ends with "S34 DONE" (also on STOP).
#   setsid -f nohup bash jobs/s24_s34.sh > runs/s24_s34.out 2>&1 < /dev/null
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "S34 $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
fin() { echo "S34 DONE" >> runs/s19_markers.log; }
R=(nn-393 nn-394); SEEDS=(2101 2102); GPUS=(0 1); ARMS=(t15h t15h)
PACK=/workspace/agents/ho_ruler_1116/pack; T15HO=/workspace/agents/ho_ruler_1116/t15_ho; AG=runs/agents/ho_ruler_1116
HC=/workspace/agents/main/ho_compose.py
log "armed (pid $$); waiting for S33C DONE"
until grep -q "^S33C DONE" runs/s19_markers.log; do sleep 60; done
until ! pgrep -f "[s]cripts/(train|rescore)_nn.py" > /dev/null; do sleep 60; done
for r in "${R[@]}"; do [ -e runs/$r ] && { log "STOP: runs/$r already exists"; fin; exit 1; }; done
grep -q -- "--holdout-randp" scripts/train_nn.py && grep -q -- "--heldout-randp" scripts/rescore_nn.py || { log "STOP: no hold-out code"; fin; exit 1; }
[ "$(ls runs/randp/train_*_randp.npy 2>/dev/null | wc -l)" = 8 ] || { log "STOP: runs/randp incomplete"; fin; exit 1; }
[ "$(ls runs/teacher15/train_*_scores.npy 2>/dev/null | wc -l)" = 8 ] || { log "STOP: runs/teacher15 incomplete"; fin; exit 1; }
[ "$(ls /workspace/avito/xfeat_f5n/*_x.npy 2>/dev/null | wc -l)" = 10 ] || { log "STOP: xfeat_f5n incomplete"; fin; exit 1; }
[ -d runs/multi_clean_tables ] && [ -f "$PACK/manifest.json" ] || { log "STOP: tables / pack missing"; fin; exit 1; }
free=$(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9)
[ "${free:-0}" -ge 3 ] || { log "STOP: only ${free} GB free"; fin; exit 1; }
TRAIN=$(ls -d data/compact/train_*_* | tr '\n' ' '); ALL=$(for d in $TRAIN; do printf -- "--train %s " "$d"; done)
SPL=$(for d in $TRAIN; do printf -- "--score-split %s " "$d"; done)
K15="--amp fp16 --ema 0.999 --distill runs/teacher15 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 12 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states"
COMMON="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --hist-mask 0.15 --mask-aux 1.0"
VC="--i2v-dir runs/multi_clean_tables"                                                         # clean B3 twin: B3 view, clean tables
VN="--i2v-dir runs/multi_clean_tables --i2v-cos 64:192 --xfeat-dir /workspace/avito/xfeat_f5n --xfeat-host --stop-aux 0.3"
HD="--f5-head 64 --f5-head-in static"
HO="--holdout-randp runs/randp --holdout-thr 0.5"
arm() { case $1 in clean) echo "$VC" ;; t15h) echo "$VN $HD" ;; esac; }
run() { gpu=$1; out=$2; seed=$3; a=$4
  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -I scripts/train_nn.py $ALL $K15 $(arm "$a") $HO --cross-layers 4 --hist-layers 3 --d 192 $COMMON --seed "$seed" --out "runs/$out" > "runs/$out.log" 2>&1; }
# CUDA smoke (3 min, one chunk), both arms in parallel; the chunk's held-out count / sha1 must match the pack
KS="${K15/--eval-every 8000/--eval-every 300}"; rm -rf runs/smoke-s34t
smoke() { gpu=$1; out=$2; a=$3
  CUDA_VISIBLE_DEVICES=$gpu timeout 1800 .venv/bin/python -I scripts/train_nn.py --train data/compact/train_000_063 $KS $(arm "$a") $HO --max-minutes 3 --cross-layers 4 --hist-layers 3 --d 192 $COMMON --seed 1 --out runs/$out > runs/$out.log 2>&1; }
smoke 0 smoke-s34t t15h; e1=$?
[ "$e1" = 0 ] || { log "STOP: CUDA smoke failed (exit $e1; runs/smoke-s34t.log)"; fin; exit 1; }
python3 -I -c "
import json
m = json.load(open('$PACK/manifest.json'))['chunks']['train_000_063']
t = json.load(open('runs/smoke-s34t/run.json'))
assert t.get('distill') == 'runs/teacher15', t.get('distill')
assert 'xfeat_f5n' in (t.get('xfeat_dir') or '') and t.get('f5_head') == 64 and t.get('i2v_dir') == 'runs/multi_clean_tables', t.get('xfeat_dir')
h = t['holdout_chunks']['train_000_063']; assert h['feeds'] == m['feeds'] == 8184 and h['sha1'] == m['sha1'], (h, m)
print('t15h params', t.get('parameters'), 'f5_cols', t.get('f5_cols'))" >> runs/smoke-s34t.log 2>&1 \
  || { log "STOP: smoke run.json is not the planned arm ($(tail -1 runs/smoke-s34t.log | cut -c1-160))"; fin; exit 1; }
log "smoke OK ($(tail -1 runs/smoke-s34t.log)); starting ${R[*]} (seeds ${SEEDS[*]}, arms ${ARMS[*]}, one per GPU)"
rm -rf runs/smoke-s34t
for i in 0 1; do [ $i -gt 0 ] && sleep 60; run ${GPUS[$i]} ${R[$i]} ${SEEDS[$i]} ${ARMS[$i]} & done
wait
for r in "${R[@]}"; do
  log "$r: $(python3 -I -c "import json; j = json.load(open('runs/$r/run.json')); print('snap_val', round(j.get('snap_val', 0), 5), 'distill', j.get('distill'), 'xfeat', bool(j.get('xfeat_dir')), 'f5_head', j.get('f5_head'), 'holdout_feeds', j.get('holdout_feeds'), 'seed', j.get('seed'))" 2>/dev/null || echo missing) test_snap $([ -f runs/$r/test_scores_snap.npy ] && echo yes || echo NO)"
done
# re-run an OOM / crash victim once, alone on its GPU (lesson of s32: every mode must re-run victims)
for i in 0 1; do r=${R[$i]}
  if [ ! -f runs/$r/test_scores_snap.npy ]; then log "$r has no test snapshot -> re-run alone on GPU ${GPUS[$i]}"; mv runs/$r runs/$r-fail1 2>/dev/null; mv runs/$r.log runs/$r-fail1.log 2>/dev/null
    run ${GPUS[$i]} $r ${SEEDS[$i]} ${ARMS[$i]}; log "$r re-run: test_snap $([ -f runs/$r/test_scores_snap.npy ] && echo yes || echo NO)"; fi
done
# held-out scoring (snapshot average of the last 6 states, only the 66,475 held-out feeds), as s29 / s33-C
score() { gpu=$1; r=$2
  [ -e runs/$r-ho ] || CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -I scripts/rescore_nn.py --run runs/$r --snap-states 6 --skip-test --heldout-randp runs/randp $SPL --out runs/$r-ho > runs/$r-ho.log 2>&1; }
score 0 nn-393 & score 1 nn-394 & wait
for r in "${R[@]}"; do [ "$(ls runs/$r-ho/train_*_ho_scores.npy 2>/dev/null | wc -l)" = 8 ] || log "WARN: runs/$r-ho incomplete"; done
# PRE-REGISTERED read-outs (written 11-18 ~08:25 MSK, before any s34 number):
# (1) teacher read (informational, blend diversity): (nn-381 -> nn-393), (nn-382 -> nn-394) = teacher15 vs teacherT15n under f5n + head.
#     FAIR T15n on the ruler: supported iff pooled log-rank t >= 2 and NDCG >= 0; rejected iff t <= -2; otherwise no evidence.
RO="nice -n 19 env OMP_NUM_THREADS=2 .venv/bin/python -I $AG/ho_readout.py --pack $PACK --pair runs/nn-381-ho,runs/nn-393-ho --pair runs/nn-382-ho,runs/nn-394-ho --require-clean"
if [ -d runs/nn-381-ho ] && [ -d runs/nn-382-ho ]; then
  $RO --name s34-teacher-raw > runs/s34_ho_teacher_raw.txt 2>&1
  $RO --name s34-teacher-fair-T15n --term T15n --terms $T15HO --beta-ref $PACK/teacher16 --json runs/s34_ho_teacher_fair.json > runs/s34_ho_teacher_fair.txt 2>&1
else log "WARN: nn-381-ho / nn-382-ho missing -> no teacher read"; fi
.venv/bin/python -I runs/proposals/r25_pair_readout.py data/compact/val --name s34-teacher --pair runs/nn-381/val_scores_snap.npy,runs/nn-393/val_scores_snap.npy \
  --pair runs/nn-382/val_scores_snap.npy,runs/nn-394/val_scores_snap.npy > runs/s34_val_teacher.txt 2>&1
# (2) v2: no composition read here (no clean twins); run it on the local ruler (runs/agents/main/ho_compose_local.py) after n81 pulls 393 / 394.
log "read-outs: teacher FAIR $(grep -i verdict runs/s34_ho_teacher_fair.txt 2>/dev/null | tail -1 | cut -c1-110) | val $(grep -i verdict runs/s34_val_teacher.txt | tail -1 | cut -c1-80)"
log "free $(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9) GB"
fin
