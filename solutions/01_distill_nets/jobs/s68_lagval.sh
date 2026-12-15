#!/bin/bash
# s68 (24.11 ~12:30 MSK): research_1123 hypothesis 1 = "val with natural lag" (runs/agents/research_1123/patches/lag/README.md).
# Vector tables built WITHOUT the last 3 train days (17-19.09; cut 2026-09-16 00:00 MSK) give val the test's lag (Tue 7-8 d ≈ public,
# Thu 9-10 d ≈ private) -> a ruler for coverage changes that is not tied to any synthetic mask (dose of T, mask variants, s67 students).
# Phase A (CPU, starts at once, ≈ 70 min; box CPU is idle next to training): lagged item2vec + audience models, val-only multi tables.
# Phase B (GPU, ≈ 20-30 min): ONLY after S67 DONE (never next to training) and ONLY if runs/S68_GPU_OK exists: rescore the
# blend members on val with the lagged tables (--i2v-dir override, model.pt, --skip-test) -> runs/nn-XXX-vlag. Exits without GPU work if
# s67 moved to another box (runs/S67_MOVED) or no OK arrives within 20 min of S67 DONE.
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export OMP_NUM_THREADS=4
log() { echo "S68 $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
fin() { echo "S68 DONE" >> runs/s19_markers.log; }
PY=.venv/bin/python; LAG=/workspace/agents/main/lag; CUT=1789506000; END=$(( $(date +%s) + 30 * 3600 ))
log "armed (pid $$): lagged-val tables (CPU now), val rescoring after S67 DONE if runs/S68_GPU_OK"
for f in $LAG/build_item2vec_lag.py $LAG/build_audience_lag.py scripts/build_multi_tables.py; do [ -f $f ] || { log "STOP: $f missing"; fin; exit 1; }; done
[ "$(md5sum < $LAG/build_item2vec_lag.py | cut -c1-8)" = e3842aa0 ] && [ "$(md5sum < $LAG/build_audience_lag.py | cut -c1-8)" = 353c09c1 ] || { log "STOP: lag builder md5"; fin; exit 1; }
[ -e runs/lagval ] && { log "STOP: runs/lagval exists"; fin; exit 1; }
mkdir -p runs/lagval
SPL_ALL=$(for d in data/compact/train_*_* data/compact/val data/compact/test; do printf -- "--split %s " "$d"; done)
t0=$(date +%s)
nice -n 10 $PY -I $LAG/build_item2vec_lag.py $SPL_ALL --workers 16 --train-max-ts $CUT --score data/compact/val --out runs/lagval/i2v_model > runs/lagval/i2v.log 2>&1 \
  || { log "STOP: lagged item2vec failed ($(tail -1 runs/lagval/i2v.log | cut -c1-150))"; fin; exit 1; }
log "lagged item2vec done ($(( ($(date +%s) - t0) / 60 )) min)"
nice -n 10 $PY -I $LAG/build_audience_lag.py $SPL_ALL --drop-shown --train-max-ts $CUT --out runs/lagval/aud_model > runs/lagval/aud.log 2>&1 \
  || { log "STOP: lagged audience failed ($(tail -1 runs/lagval/aud.log | cut -c1-150))"; fin; exit 1; }
log "lagged audience done ($(( ($(date +%s) - t0) / 60 )) min)"
nice -n 10 $PY -I scripts/build_multi_tables.py runs/lagval/tables runs/lagval/i2v_model,runs/lagval/aud_model data/compact/val > runs/lagval/tables.log 2>&1 \
  || { log "STOP: lagged tables failed ($(tail -1 runs/lagval/tables.log | cut -c1-150))"; fin; exit 1; }
log "phase A done: runs/lagval/tables ($(du -sh runs/lagval | cut -f1)); free $(df -BM --output=avail /workspace | tail -1 | tr -dc 0-9) MB"
# ---- phase B
until grep -q "^S67 DONE" runs/s19_markers.log; do
  [ -f runs/S67_MOVED ] && { log "s67 moved to another box -> no GPU work here (tables stay in runs/lagval)"; fin; exit 0; }
  [ "$(date +%s)" -ge "$END" ] && { log "STOP: S67 never finished"; fin; exit 1; }; sleep 60; done
t1=$(date +%s)
until [ -f runs/S68_GPU_OK ]; do [ $(( $(date +%s) - t1 )) -ge 1200 ] && { log "no runs/S68_GPU_OK within 20 min of S67 DONE -> no GPU work"; fin; exit 0; }; sleep 30; done
until ! pgrep -f "[s]cripts/(train|rescore)_nn.py|[t]rain_nn_hv.py|[s]core_rulermask|[h]v_run.py" > /dev/null; do sleep 30; done
M=(); for i in 701 702 703 704 705 706 715 716 717 718 671 672 673 674 901 902 903 904 905 906 907 908 909 910 771 772 773 774 \
               292 294 331 332 333 334 451 452 453 454 411 412 413 414 921 922 923 924 931 932 933 934 941 942 943 944; do
  [ -f runs/nn-$i/model.pt ] && [ -f runs/nn-$i/run.json ] && M+=(nn-$i); done
log "phase B: rescoring ${#M[@]} members on val with the lagged tables"
vl() { local gpu=$1 r=$2 hv=""; grep -q '"order_aux"' runs/$r/run.json && hv="$HVRUN"
  CUDA_VISIBLE_DEVICES=$gpu $PY -I $hv scripts/rescore_nn.py --run runs/$r --skip-test --i2v-dir runs/lagval/tables --out runs/$r-vlag > runs/$r-vlag.log 2>&1; }
HVRUN="/workspace/agents/main/hv/hv_run.py patched"
i=0; while [ $i -lt ${#M[@]} ]; do vl 0 ${M[$i]} & [ $((i + 1)) -lt ${#M[@]} ] && vl 1 ${M[$((i + 1))]} & wait; i=$((i + 2)); done
OKV=""; for r in "${M[@]}"; do [ -f runs/$r-vlag/val_scores.npy ] && OKV="$OKV $r" || log "WARN: $r-vlag missing ($(tail -1 runs/$r-vlag.log | cut -c1-100))"; done
log "ready for pull (vlag:$OKV )"
t2=$(date +%s)
until [ -f runs/S68_PULLED ]; do [ $(( $(date +%s) - t2 )) -ge 3600 ] && { log "no S68_PULLED within 60 min -> release the box"; break; }; sleep 30; done
fin
