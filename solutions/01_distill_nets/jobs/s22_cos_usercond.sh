#!/bin/bash
# Night family of 11-14 / 15 (launched ~21:00 UTC) in place of jobs/s22_t17_usercond.sh:
# the post-hoc "user ~ audience" term (#72) does NOT transfer to test, so no
# teacher built from it. What stays open is whether STUDENTS gain from user x audience relations learned on train (model-side
# changes have transferred, e.g. the multi students). 2 x 2, all model-side, one seed (1701),
# teacher-16, two per GPU, base = the multi tables (as the T16 family):
#   cos       --i2v-cos 64:192 (explicit cos(user embedding, audience) as a numeric input)
#   usercond  --user-film --ua-prod 64:192 (FiLM of the candidate token by the user + element-wise user x audience; both
#             zero-initialised; smoke-tested on nn-197 11-14)
# nn-231 (-, -), nn-232 (cos, -), nn-233 (-, usercond), nn-234 (cos, usercond). Read-outs (r25): cos = 231->232, 233->234;
# usercond = 231->233, 232->234. Markers "CU ...". A failed CUDA smoke falls back to the v6 family (jobs/s20_expaud_family.sh).
#   setsid nohup bash jobs/s22_cos_usercond.sh > runs/s22_cos_usercond.out 2>&1 < /dev/null &
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "CU $*" >> runs/s19_markers.log; }
fallback() { log "FALLBACK ($1) -> running the v6 family instead"; exec bash jobs/s20_expaud_family.sh; }
log "armed (waits for the exposure pair; 2 x 2 cos x user-conditioned candidate; fallback = v6 family)"
until grep -q -E "^EXPAUD (DONE|FAILED|not run|STOP)" runs/s19_markers.log; do sleep 60; done
while pgrep -f "[s]cripts/train_nn.py" > /dev/null; do sleep 60; done   # a re-run twin must not share the GPUs
BASE="--i2v-dir runs/multi_clean_tables"
COS="--i2v-cos 64:192"
UC="--user-film --ua-prod 64:192"
TRAIN=$(ls -d data/compact/train_*_* | tr '\n' ' ')
ALL=$(for d in $TRAIN; do printf -- "--train %s " "$d"; done)
K="--amp fp16 --ema 0.999 --distill runs/teacher16 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 12 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states"
COMMON="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --hist-mask 0.15 --mask-aux 1.0"
EBP=""; grep -q "^verdict: supported" runs/t16_end_by_page_readout.txt 2>/dev/null && EBP="--end-by-page"
log "start (disk $(df -BG --output=avail /workspace | tail -1 | tr -dc '0-9') GB free)"
KS="${K/--eval-every 8000/--eval-every 300}"; rm -rf runs/smoke-cu
CUDA_VISIBLE_DEVICES=0 timeout 1800 .venv/bin/python -I scripts/train_nn.py --train data/compact/train_000_063 $KS $BASE $COS $UC --max-minutes 3 \
    --cross-layers 4 --hist-layers 3 --d 192 $COMMON $EBP --seed 1 --out runs/smoke-cu > runs/smoke-cu.log 2>&1 \
  || fallback "CUDA smoke of the full arm (runs/smoke-cu.log)"
python3 -c "import json,sys; j = json.load(open('runs/smoke-cu/run.json')); sys.exit(0 if j.get('user_film') and j.get('ua_prod') == '64:192' and j.get('i2v_cos') else 1)" \
  || fallback "smoke run.json lacks user_film / ua_prod / i2v_cos"
rm -rf runs/smoke-cu
log "smoke OK; starting nn-231..234"
run() {  # run <gpu> <out> [extra options]
  gpu=$1; out=$2; shift 2
  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -I scripts/train_nn.py $ALL $K $BASE "$@" --cross-layers 4 --hist-layers 3 --d 192 $COMMON $EBP \
    --seed 1701 --out "runs/$out" > "runs/$out.log" 2>&1
}
[ -e runs/nn-231 ] || run 0 nn-231 &
sleep 60; [ -e runs/nn-232 ] || run 1 nn-232 $COS &
sleep 60; [ -e runs/nn-233 ] || run 0 nn-233 $UC &
sleep 60; [ -e runs/nn-234 ] || run 1 nn-234 $COS $UC &
wait
R=runs/proposals/r25_pair_readout.py
.venv/bin/python -I $R data/compact/val --name cos --pair runs/nn-231/val_scores_snap.npy,runs/nn-232/val_scores_snap.npy --pair runs/nn-233/val_scores_snap.npy,runs/nn-234/val_scores_snap.npy > runs/cu_cos_readout.txt 2>&1
.venv/bin/python -I $R data/compact/val --name usercond --pair runs/nn-231/val_scores_snap.npy,runs/nn-233/val_scores_snap.npy --pair runs/nn-232/val_scores_snap.npy,runs/nn-234/val_scores_snap.npy > runs/cu_usercond_readout.txt 2>&1
log "cos read-out: $(grep -o '^verdict: .*' runs/cu_cos_readout.txt | tail -1)"
log "usercond read-out: $(grep -o '^verdict: .*' runs/cu_usercond_readout.txt | tail -1)"
log DONE
