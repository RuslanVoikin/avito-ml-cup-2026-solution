#!/bin/bash
# Chain on the box (2026-11-17 ~00:40 MSK): after the valmask
# chain ends ("CHAIN28 DONE") and no train / rescore job is left: (1) build xfeat_f5n (15 + 4 next-appearance columns, CPU ~1 min,
# 9.3 GB) if missing, (2) swap in the held-out ruler code staged in /workspace/stage_s29 (train_nn.py f2d68c37 -> 85b890df: --holdout-randp;
# rescore_nn.py cd6ae4a5 -> 2faf5bc6: --heldout-randp; nn.py unchanged; both bit-identical when the options are off), md5-checked,
# (3) run jobs/s29_ho_family.sh (4 held-out students nn-311..314: f5 teacherT15 vs f5n teacherT15n, seeds 2101 / 2102; held-out
# scoring; read-outs). Prefix s24_ keeps the night finalizer alive. Ends with "CHAIN29 DONE".
#   setsid nohup bash jobs/s24_chain29.sh > runs/s24_chain29.out 2>&1 < /dev/null &
cd /workspace/avito || exit 1
log() { echo "CHAIN29 $*" >> runs/s19_markers.log; }
STAGE=/workspace/stage_s29
log "armed (pid $$); waiting for CHAIN28 DONE"
until grep -q "^CHAIN28 DONE" runs/s19_markers.log; do
  sleep 60
done
until ! pgrep -f "[s]cripts/(train|rescore)_nn.py" > /dev/null; do sleep 60; done
(cd "$STAGE" && md5sum -c --quiet MD5SUMS) || { log "STOP: stage md5 mismatch"; log DONE; exit 1; }
free=$(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9)
if [ "$(ls /workspace/avito/xfeat_f5n/*_x.npy 2>/dev/null | wc -l)" != 10 ]; then
  [ "${free:-0}" -ge 11 ] || { log "STOP: only ${free} GB free, xfeat_f5n needs 9.3 GB + run space"; log DONE; exit 1; }
  log "building xfeat_f5n (free ${free} GB)"
  CUDA_VISIBLE_DEVICES= nice -n 10 env OMP_NUM_THREADS=8 .venv/bin/python -I runs/proposals/build_xfeat_next.py > runs/xfeat_f5n_build.log 2>&1 \
    || { log "STOP: xfeat_f5n build failed (runs/xfeat_f5n_build.log)"; log DONE; exit 1; }
fi
[ "$(ls /workspace/avito/xfeat_f5n/*_x.npy 2>/dev/null | wc -l)" = 10 ] || { log "STOP: xfeat_f5n incomplete"; log DONE; exit 1; }
cp "$STAGE/tn_ho.py" scripts/train_nn.py.new && mv scripts/train_nn.py.new scripts/train_nn.py
cp "$STAGE/rs_ho.py" scripts/rescore_nn.py.new && mv scripts/rescore_nn.py.new scripts/rescore_nn.py
log "ruler code in place ($(md5sum scripts/train_nn.py scripts/rescore_nn.py src/avito/nn.py | awk '{print $1}' | cut -c1-8 | tr '\n' ' ')); free $(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9) GB"
bash jobs/s29_ho_family.sh; rc=$?
log "s29 ended (exit $rc); last S29 markers: $(grep '^S29' runs/s19_markers.log | tail -3 | tr '\n' '|')"
log DONE
