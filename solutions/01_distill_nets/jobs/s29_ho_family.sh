#!/bin/bash
# s29 held-out ruler family (LAUNCHED 2026-11-17 ~00:40 MSK).
# Gate: the 11-17 public probe #87 (T15n on #83), as for the f5n arm of jobs/s28_family_draft.sh.
# Code on the box: scripts/train_nn.py + scripts/rescore_nn.py with runs/agents/ho_ruler_1116/ho_ruler.patch applied
#   (cd /workspace/avito && patch -p1 < runs/agents/ho_ruler_1116/ho_ruler.patch: train_nn.py f2d68c37 -> 85b890df,
#    rescore_nn.py cd6ae4a5 -> 2faf5bc6; src/avito/nn.py 3dca47ad unchanged) and runs/agents/ho_ruler_1116/{ho_pack,ho_readout,
#    build_t15_ho}.py copied to /workspace/avito/runs/agents/ho_ruler_1116/.
# CPU prerequisites (any time before the read-out, no GPU):
#   ho_pack.py      -> PACK (exists already: /workspace/agents/ho_ruler_1116/pack, built 11-16 with teacher16 / T15 / T15n extractions)
#   build_t15_ho.py -> runs/t15_ho (honest T15s / T15n refit without the held-out feeds, ~20-40 min CPU, ~9 GB RAM peak)
# Arms (all four runs train WITHOUT the 66,475 held-out feeds: --holdout-randp runs/randp, thr 0.5), 2 runs per GPU as in s28:
#   f5   (base): nn-254 recipe (multi clean tables + i2v cos 64:192 + stop-aux 0.3, d192 4+3, 12 epochs, KD softmax w 2),
#                runs/teacherT15, xfeat_f5r (15 columns)       seeds 2101 ($B1, GPU 0) / 2102 ($B2, GPU 1)
#   f5n        : the same with runs/teacherT15n and xfeat_f5n (19 columns; runs/proposals/build_xfeat_next.py, 9.3 GB)
#                                                              seeds 2101 ($N1, GPU 0) / 2102 ($N2, GPU 1)
# Not pairable with nn-272 / nn-274: they trained on the held-out feeds (the read-out refuses them with --require-clean).
# After training: held-out scoring of each run (rescore --heldout-randp --snap-states 6 --skip-test, ~15 min per run), then the
# read-outs (CPU, ~1 min each). Markers "S29"; ends with "S29 DONE".
# Pre-registered decision (fixed before any result; power: pair se ~0.0004 NDCG raw on the held-out feeds, see power.out):
#   f5n adopted as the f5 student design  iff  FAIR(T15n) pooled log-rank t >= 2 AND FAIR(T15n) pooled NDCG >= 0 on the held-out
#                                              feeds AND the val read-out (r25, raw) has log-rank t > -2;
#   f5n rejected                           iff  FAIR(T15n) log-rank t <= -2;  otherwise no evidence (keep f5, the cheaper inputs).
#   RAW and FAIR(T15s) are printed for information (RAW favours whichever student carries more of the term).
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "S29 $*" >> runs/s19_markers.log; }
B1=${B1:-nn-311}; N1=${N1:-nn-312}; B2=${B2:-nn-313}; N2=${N2:-nn-314}
PACK=${PACK:-/workspace/agents/ho_ruler_1116/pack}; T15HO=${T15HO:-/workspace/agents/ho_ruler_1116/t15_ho}; AG=runs/agents/ho_ruler_1116
pgrep -f "[s]cripts/train_nn.py" > /dev/null && { log "STOP: a train_nn.py is running"; exit 1; }
grep -q -- "--holdout-randp" scripts/train_nn.py && grep -q -- "--heldout-randp" scripts/rescore_nn.py \
  || { log "STOP: the code on the box has no --holdout-randp / --heldout-randp (apply $AG/ho_ruler.patch)"; exit 1; }
[ "$(ls runs/randp/train_*_randp.npy 2>/dev/null | wc -l)" = 8 ] || { log "STOP: runs/randp incomplete"; exit 1; }
[ "$(ls runs/teacherT15/train_*_scores.npy 2>/dev/null | wc -l)" = 8 ] || { log "STOP: runs/teacherT15 incomplete"; exit 1; }
[ "$(ls runs/teacherT15n/train_*_scores.npy 2>/dev/null | wc -l)" = 8 ] || { log "STOP: runs/teacherT15n incomplete"; exit 1; }
[ "$(ls /workspace/avito/xfeat_f5r/*_x.npy 2>/dev/null | wc -l)" = 10 ] || { log "STOP: xfeat_f5r incomplete"; exit 1; }
[ "$(ls /workspace/avito/xfeat_f5n/*_x.npy 2>/dev/null | wc -l)" = 10 ] || { log "STOP: xfeat_f5n incomplete (build_xfeat_next.py)"; exit 1; }
[ -f "$PACK/manifest.json" ] || { log "STOP: no pack at $PACK ($AG/ho_pack.py)"; exit 1; }
TRAIN=$(ls -d data/compact/train_*_* | tr '\n' ' '); ALL=$(for d in $TRAIN; do printf -- "--train %s " "$d"; done)
SPL=$(for d in $TRAIN; do printf -- "--score-split %s " "$d"; done)
KT="--amp fp16 --ema 0.999 --distill runs/teacherT15 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 12 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states"
KTN="${KT/runs\/teacherT15/runs/teacherT15n}"
COMMON="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --hist-mask 0.15 --mask-aux 1.0"
V0="--i2v-dir runs/multi_clean_tables --i2v-cos 64:192 --xfeat-dir /workspace/avito/xfeat_f5r --xfeat-host --stop-aux 0.3"
VN="${V0/xfeat_f5r/xfeat_f5n}"
HO="--holdout-randp runs/randp --holdout-thr 0.5"
run() { gpu=$1; out=$2; seed=$3; kk=$4; shift 4
  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -I scripts/train_nn.py $ALL $kk "$@" $HO --cross-layers 4 --hist-layers 3 --d 192 $COMMON --seed "$seed" --out "runs/$out" > "runs/$out.log" 2>&1; }
# CUDA smoke of the f5n arm with the hold-out on one chunk (3 min): held-out count and sha1 of train_000_063 must match the pack
KS="${KTN/--eval-every 8000/--eval-every 300}"; rm -rf runs/smoke-s29
CUDA_VISIBLE_DEVICES=0 timeout 1800 .venv/bin/python -I scripts/train_nn.py --train data/compact/train_000_063 $KS $VN $HO --max-minutes 3 --cross-layers 4 --hist-layers 3 --d 192 $COMMON --seed 1 --out runs/smoke-s29 > runs/smoke-s29.log 2>&1 \
  || { log "STOP: CUDA smoke failed (runs/smoke-s29.log)"; exit 1; }
python3 -I -c "
import json; j = json.load(open('runs/smoke-s29/run.json')); m = json.load(open('$PACK/manifest.json'))['chunks']['train_000_063']
c = j['holdout_chunks']['train_000_063']; assert c['feeds'] == m['feeds'] == 8184 and c['sha1'] == m['sha1'], (c, m)" \
  || { log "STOP: smoke run.json hold-out != pack (8184 feeds, sha1 0b448e10)"; exit 1; }
rm -rf runs/smoke-s29; log "smoke OK; starting $B1 / $N1 (seed 2101, GPU 0) and $B2 / $N2 (seed 2102, GPU 1), all with $HO"
[ -e runs/$B1 ] || run 0 $B1 2101 "$KT" $V0 &
sleep 60; [ -e runs/$B2 ] || run 1 $B2 2102 "$KT" $V0 &
sleep 60; [ -e runs/$N1 ] || run 0 $N1 2101 "$KTN" $VN &
sleep 60; [ -e runs/$N2 ] || run 1 $N2 2102 "$KTN" $VN &
wait
for r in $B1 $N1 $B2 $N2; do
  log "$r: $(python3 -I -c "import json; j = json.load(open('runs/$r/run.json')); print('snap_val', round(j.get('snap_val', 0), 5), 'holdout_feeds', j.get('holdout_feeds'))" 2>/dev/null || echo missing)"
done
# held-out scoring: the snapshot average (last 6 states = val_scores_snap.npy's), only the 66,475 held-out feeds of the 8 chunks
score() { gpu=$1; r=$2
  [ -e runs/$r-ho ] || CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -I scripts/rescore_nn.py --run runs/$r --snap-states 6 --skip-test --heldout-randp runs/randp $SPL --out runs/$r-ho > runs/$r-ho.log 2>&1; }
score 0 $B1 & score 1 $B2 & wait
score 0 $N1 & score 1 $N2 & wait
for r in $B1 $N1 $B2 $N2; do [ "$(ls runs/$r-ho/train_*_ho_scores.npy 2>/dev/null | wc -l)" = 8 ] || log "WARN: runs/$r-ho incomplete"; done
# read-outs (CPU): held-out RAW / FAIR(T15n) / FAIR(T15s), then val (r25) as in s28
RO="nice -n 19 env OMP_NUM_THREADS=2 .venv/bin/python -I $AG/ho_readout.py --pack $PACK --pair runs/$B1-ho,runs/$N1-ho --pair runs/$B2-ho,runs/$N2-ho --require-clean"
$RO --name f5n-raw > runs/s29_ho_raw.txt 2>&1
if [ -f "$T15HO/report.json" ]; then
  $RO --name f5n-fair-T15n --term T15n --terms $T15HO --beta-ref $PACK/teacher16 --json runs/s29_ho_fair_T15n.json > runs/s29_ho_fair_T15n.txt 2>&1
  $RO --name f5n-fair-T15s --term T15s --terms $T15HO --beta-ref $PACK/teacher16 > runs/s29_ho_fair_T15s.txt 2>&1
else log "WARN: no $T15HO (build_t15_ho.py): FAIR read-outs skipped"; fi
.venv/bin/python -I runs/proposals/r25_pair_readout.py data/compact/val --name f5n --pair runs/$B1/val_scores_snap.npy,runs/$N1/val_scores_snap.npy \
  --pair runs/$B2/val_scores_snap.npy,runs/$N2/val_scores_snap.npy > runs/s29_val_readout.txt 2>&1
for f in s29_ho_raw s29_ho_fair_T15n s29_ho_fair_T15s s29_val_readout; do
  [ -f runs/$f.txt ] && log "$f: $(grep -o 'verdict[^:]*: .*' runs/$f.txt | tail -2 | tr '\n' ' ')"
done
log DONE
