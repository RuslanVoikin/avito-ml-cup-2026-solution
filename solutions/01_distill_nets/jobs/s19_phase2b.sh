# Session 19, phase 2 (keep the box, run generation 12 overnight right after gen-11).
# phase2b (2026-11-11 13:50 UTC): same as jobs/s19_phase2.sh + the teacher-12 composition rule (newest generation only if not worse on val).
# Replaces the small-recipe audience / co-engagement gates (small gates overstate input gains at full scale; the
# co-engagement vectors are intrinsically weak) and the separate MC job.
# At GEN11_DONE:
#   1. MC-dropout check: nn-159 val MC-8 vs its deterministic 0.39381 -> MC8_GAIN marker (pre-registered: >= +0.001)
#   2. teacher-12 = z-avg of nn-159, nn-162, nn-163 (gen-10 content students) + nn-165..168 (gen-11 item2vec / GPSD)
#   3. GPSD-v2 vectors: scripts/pretrain_ids.py --all-action 16 (PinnerFormer dense all-action), warm start from item2vec
#   4. gen-12 students (d192 4+3 SSL, KD w 2 from teacher-12, 12 ep):
#        GPU 1: nn-169 = seed 501 with the better gen-11 vectors (PRE-REGISTERED: GPSD if mean snap(nn-167, nn-168)
#               >= mean snap(nn-165, nn-166), else item2vec); nn-170 = the same + --pep-gates (PEPNet, KDD 2023), seed 501 (pair: nn-169)
#        GPU 0: nn-171 = GPSD-v2 vectors, seed 501 (pair: nn-169)   nn-172 = audience vectors (128-d), seed 501 (pair: nn-169)
#   5. after gen-12, if MC8_GAIN >= +0.001 (same-checkpoint test): HONEST snapshot MC — rescore nn-169..172 from their saved
#      snapshot weights with 4 dropout passes per state (runs/<r>-snapmc4) and compare with the plain snapshots (SNAPMC_GAIN);
#      model.pt is the best-val checkpoint, so MC on it would inherit val-selection bias in blend comparisons
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "^GEN11_DONE" runs/s19_markers.log 2>/dev/null; do sleep 60; done; sleep 60
SPL_ALL="$(for d in data/compact/train_*_*; do printf -- "--split %s " "$d"; done) --split data/compact/val --split data/compact/test"
TABLE_SPLITS="$(ls -d data/compact/train_*_*) data/compact/val data/compact/test"
SPLITS=$(for d in data/compact/train_*_*; do printf -- "--score-split %s " "$d"; done)
rm -rf runs/i2v_eng_tables   # co-engagement gate dropped: free 20+ GB
# 1. MC check (GPU 0, small)
( CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/rescore_nn.py --run runs/nn-159 --skip-test --mc-dropout 8 --batch-size 128 --out runs/nn-159-mc8val > runs/nn-159-mc8val.log 2>&1
  .venv/bin/python - >> runs/s19_markers.log <<'PY'
import json
mc = json.load(open("runs/nn-159-mc8val/run.json"))["val"]; det = json.load(open("runs/nn-159-tr/run.json"))["val"]
print(f"MC8_GAIN {mc - det:+.5f}")
PY
) &
# 2. rescore the teacher-12 members on the train chunks (nn-159 / 162 / 163 were rescored for teacher-11 already)
lane() { gpu=$1; shift; for r in "$@"; do CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -I scripts/rescore_nn.py --run runs/$r --skip-test $SPLITS --out runs/$r-tr > runs/$r-tr.log 2>&1; echo "RESCORED $r"; done; }
lane 0 nn-165 nn-167 &
lane 1 nn-166 &
lane 1 nn-168 &
wait
for r in nn-159 nn-162 nn-163 nn-165 nn-166 nn-167 nn-168; do until [ -f runs/$r-tr/run.json ]; do sleep 30; done; done
CHUNKS=$(for d in data/compact/train_*_*; do printf -- "--split %s " "$d"; done)
# teacher-12 composition (rule added 2026-11-11 13:50 UTC, before GEN11_DONE; lesson of 11-05: the newest generation alone
# beat the mixed teacher on val (+0.0006) and gave better students (+0.0008)): gen-11 only if the z-mean of their honest val
# snapshots >= the z-mean with nn-159 / 162 / 163 added, else the mixed 7 (jobs/s19_teacher_rule.py; fallback: mixed)
T12=$(.venv/bin/python -I jobs/s19_teacher_rule.py --new nn-165,nn-166,nn-167,nn-168 --old nn-159,nn-162,nn-163 2> runs/teacher12_rule.log)
[ -n "$T12" ] || T12="nn-159 nn-162 nn-163 nn-165 nn-166 nn-167 nn-168"
echo "TEACHER12_MEMBERS $T12 | $(tail -1 runs/teacher12_rule.log)" >> runs/s19_markers.log
RUNS=$(for r in $T12; do printf -- "--run runs/%s-tr " "$r"; done)
.venv/bin/python -I scripts/make_teacher.py $CHUNKS $RUNS --out runs/teacher12 > runs/teacher12.log 2>&1 && echo TEACHER12_DONE >> runs/s19_markers.log
# pre-registered vector choice for nn-169 / nn-170
VEC=$(.venv/bin/python - <<'PY'
import json
s = {r: json.load(open(f"runs/{r}/run.json"))["snap_val"] for r in ("nn-165", "nn-166", "nn-167", "nn-168")}
gpsd, sg = (s["nn-167"] + s["nn-168"]) / 2, (s["nn-165"] + s["nn-166"]) / 2
print("runs/gpsd_tables_full" if gpsd >= sg else "runs/i2v_tables")
PY
)
echo "GEN12_VECTORS $VEC" >> runs/s19_markers.log
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
K="--amp fp16 --ema 0.999 --distill runs/teacher12 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 12 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states"
ARCH="--cross-layers 4 --hist-layers 3 --d 192 --fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --hist-mask 0.15 --mask-aux 1.0"
# GPU 1: the two main gen-12 students
( CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/train_nn.py $ALL $K $ARCH --i2v-dir $VEC --seed 501 --out runs/nn-169 > runs/nn-169.log 2>&1 &
  sleep 180
  CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/train_nn.py $ALL $K $ARCH --i2v-dir $VEC --pep-gates --seed 501 --out runs/nn-170 > runs/nn-170.log 2>&1 &
  wait ) &
# GPU 0: GPSD-v2 vectors, then the GPSD-v2 and audience students
( CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/pretrain_ids.py $SPL_ALL --out runs/gpsd2_model_full --init runs/i2v_model \
      --epochs 2 --batch 256 --negatives 4096 --all-action 16 > runs/gpsd2_full.log 2>&1
  nice -n 10 .venv/bin/python -I scripts/build_i2v_tables.py runs/gpsd2_model_full runs/gpsd2_tables_full $TABLE_SPLITS > runs/gpsd2_tables.log 2>&1
  echo GPSD2_READY >> runs/s19_markers.log
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $K $ARCH --i2v-dir runs/gpsd2_tables_full --seed 501 --out runs/nn-171 > runs/nn-171.log 2>&1 &
  sleep 180
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $K $ARCH --i2v-dir runs/aud_tables --seed 501 --out runs/nn-172 > runs/nn-172.log 2>&1 &
  wait ) &
wait
echo GEN12_DONE >> runs/s19_markers.log
# 5. honest MC on the gen-12 snapshot states (if the same-checkpoint check passed)
if .venv/bin/python -c "import re, sys; m = re.findall(r'MC8_GAIN ([+-][0-9.]+)', open('runs/s19_markers.log').read()); sys.exit(0 if m and float(m[-1]) >= 0.001 else 1)"; then
  mlane() { gpu=$1; shift; for r in "$@"; do CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -I scripts/rescore_nn.py --run runs/$r --snap-states 6 --mc-dropout 4 --batch-size 128 --out runs/$r-snapmc4 > runs/$r-snapmc4.log 2>&1; done; }
  mlane 0 nn-171 nn-172 &
  mlane 1 nn-169 nn-170 &
  wait
  .venv/bin/python - >> runs/s19_markers.log <<'PY'
import json
gains = []
for r in ("nn-169", "nn-170", "nn-171", "nn-172"):
    try:
        gains.append(json.load(open(f"runs/{r}-snapmc4/run.json"))["val"] - json.load(open(f"runs/{r}/run.json"))["snap_val"])
    except Exception:
        pass
print(f"SNAPMC_GAIN {sum(gains) / max(len(gains), 1):+.5f} over {len(gains)} students: " + " ".join(f"{g:+.5f}" for g in gains))
PY
fi
echo MCDROP_DONE >> runs/s19_markers.log
