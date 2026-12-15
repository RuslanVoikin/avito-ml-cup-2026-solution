#!/bin/bash
# DRAFT (2026-11-14 late evening, not launched; PREFERRED over s22_teacher17_family.sh): 2 x 2 "teacher-17" x
# "user-conditioned candidate" (--user-film + --ua-prod 64:192) on one control, seed 1701, two per GPU
# (~8.5 h after ~40 min of preparation). The post-hoc "user ~ item audience" term adds +0.0005...+0.0009 over EVERY base
# tried (Brich, teacher-16 +0.00062, the T16 family, single students), i.e. no model holds it yet:
#   teacher-17 = teacher-16 + (-0.0293 has + 0.0529 z_cold + 0.0917 z_warm) on train rows (scripts/build_teacher_term.py;
#                weights fit on val over teacher-16's own z-mean form, T 80 neighbour weights; val 0.39813 -> 0.39865)
#   usercond   = --user-film (FiLM of the candidate token by the user embedding) + --ua-prod 64:192 (element-wise user x
#                audience -> linear), both zero-initialised; the students reach the user only through one key token and u_cos,
#                which is why the post-hoc term pays (+0.004 on short histories); smoke-tested on nn-197 (11-14):
#                default path identical, identity at init, gradients reach both layers in train mode
#   (the cold features are still built: teacher-17's term needs them on train rows)
# every arm: --i2v-cos 64:192 (explicit cos(user, audience) = the warm part as an input; family v6 of 11-14 tells whether it
# helps students on its own - if it does NOT, drop COS below before launching).
# nn-231 (t16, -), nn-232 (t17, -), nn-233 (t16, usercond), nn-234 (t17, usercond). Read-outs (r25): teacher = 231->232,
# 233->234; usercond = 231->233, 232->234. Markers "T17U ...". Needs PUSHED: src/avito/nn.py + scripts/train_nn.py with
# --user-film / --ua-prod (local md5 d12092b9 / see EXPERIMENTS), scripts/build_pseudo_audience.py (v4 + --temp),
# scripts/build_nbr_xfeat.py, scripts/build_teacher_term.py (nn.py / train_nn.py on the box already support --i2v-cos and
# --xfeat-dir). Disk: runs/teacher17 ≈ 1 GB; pseudo tables / features live in /dev/shm.
#   BASE="--i2v-dir runs/multi_clean_tables" setsid nohup bash jobs/s22_t17_usercond.sh > runs/s22_t17_usercond.out 2>&1 < /dev/null &
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "T17U $*" >> runs/s19_markers.log; }
free_gb() { df -BG --output=avail /workspace | tail -1 | tr -dc '0-9'; }
BASE=${BASE:-"--i2v-dir runs/multi_clean_tables"}
COS="--i2v-cos 64:192"
UC="--user-film --ua-prod 64:192"
SPLITS=$(ls -d data/compact/train_*_* | tr '\n' ' ')" data/compact/val data/compact/test"
TRAIN=$(ls -d data/compact/train_*_* | tr '\n' ' ')
SPL=$(for d in $SPLITS; do printf -- "--split %s " "$d"; done)
SHM=/dev/shm/t17; mkdir -p $SHM
# LAUNCHED 11-14 ~20:25 UTC in place of the v6 family: waits for the exposure pair; if any preparation step or the
# CUDA smoke fails, it falls back to the v6 family (jobs/s20_expaud_family.sh, 2 x 2 stop-aux x cos) so the night is not lost.
fallback() { log "FALLBACK ($1) -> running the v6 family instead"; exec bash jobs/s20_expaud_family.sh; }
log "armed (waits for the exposure pair; fallback = v6 family)"
until grep -q -E "^EXPAUD (DONE|FAILED|not run|STOP)" runs/s19_markers.log; do sleep 60; done
while pgrep -f "[s]cripts/train_nn.py" > /dev/null; do sleep 60; done   # a re-run twin must not share the GPUs
log "start (base: $BASE $COS; disk $(free_gb) GB, /dev/shm $(df -BG --output=avail /dev/shm | tail -1 | tr -dc '0-9') GB)"
[ "$(free_gb)" -ge 4 ] || fallback "less than 4 GB free on /workspace"
# 1. pseudo-audience numerator tables with per-feed-group pools (GPU 1), 2. nbr features, 3. teacher-17
[ "$(ls $SHM/pseudoaud/*_i2v.npz 2>/dev/null | wc -l)" = 10 ] || CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/build_pseudo_audience.py \
    --multi runs/multi_clean_tables --out $SHM/pseudoaud $SPL --device cuda --knn 10 --lam 20 --numerator --group-feeds 20000 --temp 80 \
    > runs/t17_pseudoaud.log 2>&1 || fallback "pseudo tables (runs/t17_pseudoaud.log)"
nice -n 5 .venv/bin/python -I scripts/build_nbr_xfeat.py $SHM/pseudoaud $SHM/nbrx $SPLITS > runs/t17_nbrx.log 2>&1 \
  || fallback "nbr features (runs/t17_nbrx.log)"
nice -n 5 .venv/bin/python -I scripts/build_teacher_term.py --teacher runs/teacher16 --nbrx $SHM/nbrx --multi runs/multi_clean_tables \
    --weights=-0.0293,0.0529,0.0917 --out runs/teacher17 $TRAIN > runs/t17_teacher.log 2>&1 || fallback "teacher-17 (runs/t17_teacher.log)"
[ "$(ls runs/teacher17/train_*_scores.npy 2>/dev/null | wc -l)" = 8 ] || fallback "teacher-17 incomplete"
log "prepared: nbrx val $(grep '^val:' runs/t17_nbrx.log); teacher-17 $(tail -n 1 runs/t17_teacher.log)"
# 4. students
ALL=$(for d in $TRAIN; do printf -- "--train %s " "$d"; done)
KD="--amp fp16 --ema 0.999 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 12 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states"
COMMON="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --hist-mask 0.15 --mask-aux 1.0"
EBP=""; grep -q "^verdict: supported" runs/t16_end_by_page_readout.txt 2>/dev/null && EBP="--end-by-page"
run() {  # run <gpu> <out> <teacher dir> [extra options]
  gpu=$1; out=$2; teacher=$3; shift 3
  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -I scripts/train_nn.py $ALL $KD --distill "$teacher" $BASE $COS "$@" --cross-layers 4 --hist-layers 3 \
    --d 192 $COMMON $EBP --seed 1701 --out "runs/$out" > "runs/$out.log" 2>&1
}
KS="${KD/--eval-every 8000/--eval-every 300}"; rm -rf runs/smoke-t17
CUDA_VISIBLE_DEVICES=0 timeout 1800 .venv/bin/python -I scripts/train_nn.py --train data/compact/train_000_063 $KS --distill runs/teacher17 $BASE $COS \
    $UC --max-minutes 3 --cross-layers 4 --hist-layers 3 --d 192 $COMMON $EBP --seed 1 --out runs/smoke-t17 > runs/smoke-t17.log 2>&1 \
  || fallback "CUDA smoke of the full arm (runs/smoke-t17.log)"
rm -rf runs/smoke-t17
log "smoke OK; starting nn-231..234"
[ -e runs/nn-231 ] || run 0 nn-231 runs/teacher16 &
sleep 60; [ -e runs/nn-232 ] || run 1 nn-232 runs/teacher17 &
sleep 60; [ -e runs/nn-233 ] || run 0 nn-233 runs/teacher16 $UC &
sleep 60; [ -e runs/nn-234 ] || run 1 nn-234 runs/teacher17 $UC &
wait
R=runs/proposals/r25_pair_readout.py
.venv/bin/python -I $R data/compact/val --name teacher17 --pair runs/nn-231/val_scores_snap.npy,runs/nn-232/val_scores_snap.npy --pair runs/nn-233/val_scores_snap.npy,runs/nn-234/val_scores_snap.npy > runs/t17u_teacher_readout.txt 2>&1
.venv/bin/python -I $R data/compact/val --name usercond --pair runs/nn-231/val_scores_snap.npy,runs/nn-233/val_scores_snap.npy --pair runs/nn-232/val_scores_snap.npy,runs/nn-234/val_scores_snap.npy > runs/t17u_usercond_readout.txt 2>&1
log "teacher-17 read-out: $(grep -o '^verdict: .*' runs/t17u_teacher_readout.txt | tail -1)"
log "usercond read-out: $(grep -o '^verdict: .*' runs/t17u_usercond_readout.txt | tail -1)"
log DONE
