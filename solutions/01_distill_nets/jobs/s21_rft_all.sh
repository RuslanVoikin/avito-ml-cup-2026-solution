#!/bin/bash
# DRAFT for 2026-11-15 (2026-11-14, not launched): domain fine-tune of every final student, run ONLY if the
# RFT read-out (runs/rft_readout.txt, pairs pft -> rft for nn-184 / nn-192) is "supported" (pre-registered morning plan).
# Same settings as jobs/s20_rft.sh: 2 epochs on train feeds with P(randomized) > 0.5 (runs/randp), lr 1e-4, EMA 0.99,
# teacher-16, seed 11, each student with ITS OWN vector views (read from its run.json). Two per GPU, ~30 min each.
# LIST = space-separated run names (default: the multi students and the T16 family; add nn-199 nn-200 nn-201..204 if wanted).
#   LIST="nn-194 nn-195 ..." setsid nohup bash jobs/s21_rft_all.sh > runs/s21_rft_all.out 2>&1 < /dev/null &
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "RFTALL $*" >> runs/s19_markers.log; }
grep -q "^verdict: supported" runs/rft_readout.txt 2>/dev/null || { log "not run: RFT not supported"; exit 0; }
LIST=${LIST:-"nn-195 nn-196 nn-197 nn-198"}   # nn-184 / nn-192: rft runs exist (jobs/s20_rft.sh); nn-194 needs runs/aud_small_tables (deleted by the pair job) -> not possible
TRAIN=$(ls -d data/compact/train_*_* | tr '\n' ' ')
ALL=$(for d in $TRAIN; do printf -- "--train %s " "$d"; done)
FT="--amp fp16 --fast --epochs 2 --lr 1e-4 --ema 0.99 --eval-every 250 --snap-evals 3 --distill runs/teacher16 --distill-form softmax --distill-weight 2.0 --feed-p-dir runs/randp --feed-p-min 0.5"
views_of() {  # the student's own vector options, from its run.json
  python3 - "$1" <<'PY'
import json, sys
j = json.load(open(f"runs/{sys.argv[1]}/run.json"))
opts = []
if j.get("i2v_dir"): opts += ["--i2v-dir", j["i2v_dir"]]
if j.get("i2v_flags", 1) > 1: opts += ["--i2v-flags", str(j["i2v_flags"])]
if j.get("i2v_cos"): opts += ["--i2v-cos", j["i2v_cos"] if isinstance(j["i2v_cos"], str) else ",".join(f"{a}:{b}" for a, b in j["i2v_cos"])]
if j.get("xfeat_dir"): opts += ["--xfeat-dir", j["xfeat_dir"]]
print(" ".join(opts))
PY
}
ft() {  # ft <gpu> <base run>
  [ -e "runs/$2-rft" ] || CUDA_VISIBLE_DEVICES=$1 .venv/bin/python -I scripts/train_nn.py $ALL --init "runs/$2" $FT $(views_of "$2") --seed 11 --out "runs/$2-rft" > "runs/$2-rft.log" 2>&1
}
log "starting: $LIST"
set -- $LIST
while [ $# -gt 0 ]; do
  ft 0 "$1" & a=$!; shift
  if [ $# -gt 0 ]; then ft 1 "$1" & shift; fi
  wait
done
for r in $LIST; do
  log "$r-rft: $(python3 -c "import json; j = json.load(open('runs/$r-rft/run.json')); print('snap', round(j.get('snap_val', 0), 5))" 2>/dev/null || echo missing)"
done
log DONE
