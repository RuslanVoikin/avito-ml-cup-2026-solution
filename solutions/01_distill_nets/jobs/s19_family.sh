#!/bin/bash
# Gen-16 family, started automatically after the night prep (2026-11-13:
# run the pre-registered family overnight instead of waiting for the morning). All decisions are the
# rules fixed in advance (rounds 11 / 18 / 19):
#   - no family unless the night prep built runs/multi_clean_tables (= the multi-vector replication held, >= +0.0005);
#   - small audiences join (runs/aud_small_tables) only if the nn-184 -> nn-194 coverage read-out passes the round-19 rule:
#     newly covered contacts up >= 2.5 se, other contacts within 2 se of zero, overall NDCG >= -0.0005;
#   - 4 students, teacher-15, 12 epochs, the gen-15 recipe: seeds 1001 / 1101 (twins: nn-183 / nn-193 item2vec,
#     nn-184 / nn-192 leaky multi) x --end-by-page off / on (the factor is read by the mean of the two same-seed pairs);
#   - a 3-minute GPU smoke run with every option of the family first; no family if it fails.
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LIMIT=$(date -d "2026-11-14 04:00 UTC" +%s)
log() { echo "FAMILY $*" >> runs/s19_markers.log; }
log "armed (waits for the night prep and the nn-194 read-out)"
until grep -q "^NIGHTPREP_DONE\|^NIGHTPREP skipped\|^NIGHTPREP stopped\|^NIGHTPREP FAILED" runs/s19_markers.log || [ "$(date +%s)" -ge "$LIMIT" ]; do sleep 120; done
if ! grep -q "^NIGHTPREP_DONE multi_clean_tables=10" runs/s19_markers.log || [ "$(ls runs/multi_clean_tables/*_i2v.npz 2>/dev/null | wc -l)" != 10 ]; then
  log "not started: no complete runs/multi_clean_tables (night prep skipped, stopped or failed)"; exit 0
fi
until grep -q "^READOUT_DONE" runs/s19_markers.log || [ "$(date +%s)" -ge "$LIMIT" ]; do sleep 60; done
SMALL=$(python3 - <<'EOF'
import re
try:
    t = open("runs/r19_readout_184_194.txt").read()
    overall = float(re.search(r"B - A ([+-][0-9.]+) \+- [0-9.]+", t).group(1))
    cov = re.search(r"covered contacts\s+n\s+\d+ \| log-rank gain of B ([+-][0-9.]+) \+- ([0-9.]+)", t)
    oth = re.search(r"other contacts\s+n\s+\d+ \| log-rank gain of B ([+-][0-9.]+) \+- ([0-9.]+)", t)
    ok = float(cov.group(1)) >= 2.5 * float(cov.group(2)) and abs(float(oth.group(1))) < 2 * float(oth.group(2)) and overall >= -0.0005
    print(f"{int(ok)} overall {overall:+.5f}, covered {cov.group(1)} +- {cov.group(2)}, other {oth.group(1)} +- {oth.group(2)}")
except Exception as error:
    print(f"0 read-out missing or unreadable ({type(error).__name__})")
EOF
)
TABLES=runs/multi_clean_tables
[ "${SMALL%% *}" = 1 ] && TABLES=runs/multi_clean_tables,runs/aud_small_tables
log "small audiences: ${SMALL#* } -> tables $TABLES"
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
K="--amp fp16 --ema 0.999 --distill runs/teacher15 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 12 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states"
COMMON="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --hist-mask 0.15 --mask-aux 1.0"
gpu_free() { [ "$(nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader | wc -l)" = 0 ]; }
until { gpu_free 0 && gpu_free 1; } || [ "$(date +%s)" -ge "$LIMIT" ]; do sleep 60; done
rm -rf runs/smoke-family
KS="${K/--eval-every 8000/--eval-every 300}"  # the smoke run evaluates (and snapshots) like a real run within its 3 minutes
CUDA_VISIBLE_DEVICES=0 timeout 1800 .venv/bin/python -I scripts/train_nn.py --train data/compact/train_000_063 $KS --max-minutes 3 --i2v-dir "$TABLES" --cross-layers 4 --hist-layers 3 --d 192 $COMMON --end-by-page --seed 1 --out runs/smoke-family > runs/smoke-family.log 2>&1
if [ $? != 0 ] || ! python3 -c "import json,sys; sys.exit(0 if json.load(open('runs/smoke-family/run.json')).get('end_by_page') else 1)" 2>/dev/null; then
  log "not started: GPU smoke run failed (runs/smoke-family.log)"; exit 1
fi
log "smoke OK ($(grep -o '"val": [0-9.]*' runs/smoke-family.log | tail -1)); starting nn-195..198"
rm -rf runs/smoke-family
student() {  # student <gpu> <out> <seed> [extra options]
  gpu=$1; out=$2; seed=$3; shift 3
  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -I scripts/train_nn.py $ALL $K --i2v-dir "$TABLES" --cross-layers 4 --hist-layers 3 --d 192 $COMMON "$@" --seed "$seed" --out "runs/$out" > "runs/$out.log" 2>&1
}
[ -e runs/nn-195 ] || student 0 nn-195 1001 &
sleep 60
[ -e runs/nn-196 ] || student 0 nn-196 1001 --end-by-page &
sleep 60
[ -e runs/nn-197 ] || student 1 nn-197 1101 &
sleep 60
[ -e runs/nn-198 ] || student 1 nn-198 1101 --end-by-page &
log "nn-195 (1001) / nn-196 (1001, end-by-page) on GPU 0, nn-197 (1101) / nn-198 (1101, end-by-page) on GPU 1, tables $TABLES"
wait
log DONE
