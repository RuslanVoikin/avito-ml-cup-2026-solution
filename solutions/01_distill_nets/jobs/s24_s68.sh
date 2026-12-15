#!/bin/bash
# s68 phase B, RE-ARMED (24.11 ~15:45 MSK) after research_1123 «Дополнение 8»; runs on the box as jobs/s24_s68.sh.
#  * runs/lagval/tables is now the HYBRID table (w68h; the raw lagged table measured the rotation of a retrained skip-gram) -> refuses
#    to rescore unless runs/lagval/HYBRID_OK holds the md5 of the table on the read path;
#  * 20 more members: 311-314, 401-404, 707-714 (the second final's base under lag) and 381-384 (composition test of 18 public probes).
# Phase A (tables) was done by the first s68 (10:31 UTC); this is phase B only, same markers, same flags (S68_GPU_OK / S68_PULLED).
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export OMP_NUM_THREADS=4
log() { echo "S68 $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
fin() { echo "S68 DONE" >> runs/s19_markers.log; }
PY=.venv/bin/python; END=$(( $(date +%s) + 30 * 3600 ))
HVRUN="/workspace/agents/main/hv/hv_run.py patched"
log "re-armed (pid $$): phase B only, hybrid lagged table, 74 members; waits for S67 DONE"
until grep -q "^S67 DONE" runs/s19_markers.log; do
  [ -f runs/S67_MOVED ] && { log "s67 moved to another box -> no GPU work here"; fin; exit 0; }
  [ "$(date +%s)" -ge "$END" ] && { log "STOP: S67 never finished"; fin; exit 1; }; sleep 60; done
t1=$(date +%s)
until [ -f runs/S68_GPU_OK ]; do [ $(( $(date +%s) - t1 )) -ge 1200 ] && { log "no runs/S68_GPU_OK within 20 min of S67 DONE -> no GPU work"; fin; exit 0; }; sleep 30; done
[ -f runs/lagval/HYBRID_OK ] && [ -f runs/lagval/tables/val_i2v.npz ] && [ "$(md5sum < runs/lagval/tables/val_i2v.npz | cut -c1-8)" = "$(cat runs/lagval/HYBRID_OK)" ] \
  || { log "STOP: runs/lagval/tables is not the verified hybrid table -> no rescoring"; fin; exit 1; }
until ! pgrep -f "[s]cripts/(train|rescore)_nn.py|[t]rain_nn_hv.py|[s]core_rulermask|[h]v_run.py" > /dev/null; do sleep 30; done
M=(); for i in 701 702 703 704 705 706 715 716 717 718 671 672 673 674 901 902 903 904 905 906 907 908 909 910 771 772 773 774 \
               292 294 331 332 333 334 451 452 453 454 411 412 413 414 921 922 923 924 931 932 933 934 941 942 943 944 \
               311 312 313 314 401 402 403 404 707 708 709 710 711 712 713 714 381 382 383 384; do
  [ -f runs/nn-$i/model.pt ] && [ -f runs/nn-$i/run.json ] && M+=(nn-$i); done
log "phase B: rescoring ${#M[@]} members on val with the hybrid lagged table"
vl() { local gpu=$1 r=$2 hv=""; grep -q '"order_aux"' runs/$r/run.json && hv="$HVRUN"
  CUDA_VISIBLE_DEVICES=$gpu $PY -I $hv scripts/rescore_nn.py --run runs/$r --skip-test --i2v-dir runs/lagval/tables --out runs/$r-vlag > runs/$r-vlag.log 2>&1; }
i=0; while [ $i -lt ${#M[@]} ]; do vl 0 ${M[$i]} & [ $((i + 1)) -lt ${#M[@]} ] && vl 1 ${M[$((i + 1))]} & wait; i=$((i + 2)); done
OKV=""; for r in "${M[@]}"; do [ -f runs/$r-vlag/val_scores.npy ] && OKV="$OKV $r" || log "WARN: $r-vlag missing ($(tail -1 runs/$r-vlag.log | cut -c1-100))"; done
log "ready for pull (vlag:$OKV )"
t2=$(date +%s)
until [ -f runs/S68_PULLED ]; do [ $(( $(date +%s) - t2 )) -ge 3600 ] && { log "no S68_PULLED within 60 min -> release the box"; break; }; sleep 30; done
fin
