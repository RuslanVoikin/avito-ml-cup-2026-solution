#!/bin/bash
# Lineage-B pilot (research round 13; prepared 2026-11-13, launched only after a separate decision): two label-only 12-epoch
# runs WITHOUT --distill, so neither ever sees the main lineage's teacher logits.
#   nn-190 = design B, seed 2002: runs/multi_tables (item2vec 64 + audience 128; runs/aud_tables was deleted in the disk
#            clean-up), 4 cross + 4 history layers, --interleave --key-mix --num-emb 8 --user-tokens 4
#   nn-191 = control, seed 2001: the standard gen-15 student recipe (runs/i2v_tables, 4 cross + 3 history, d192)
# Placement uses the GPUs gen-15 leaves idle: B on GPU 0 once the deep nn-185 and the polish pair are done, the control on
# GPU 1 once the wide nn-186 is done or has crashed (each needs its GPU free for two checks 5 min apart; the 5 min also
# cover the tail script's 150 s + 60 s gap before it launches the polish pair on GPU 0). Named jobs/s19_* so that
# scripts/night_finalize.sh waits for it (relaunch the finalizer with a deadline after the pilot's expected end).
# Gate, fixed in advance (read in the morning): corr(B, control) <= 0.955 (mean product of within-feed z-scores over all
# val rows, as in runs/proposals/r11_bench_read.py) AND honest val(B) >= honest val(control) - 0.0015; else stop lineage B.
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LATEST_B=$(date -d "2026-11-13 22:00 UTC" +%s)    # no 7-h run starts after these
LATEST_C=$(date -d "2026-11-14 00:30 UTC" +%s)
done_run() { python3 -c "import json,sys; sys.exit(0 if json.load(open('runs/$1/run.json')).get('snap_val') else 1)" 2>/dev/null; }
gpu_free() { [ "$(nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader | wc -l)" = 0 ]; }
free_twice() { gpu_free "$1" && sleep 300 && gpu_free "$1"; }
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
P="--amp fp16 --ema 0.999 --eval-every 8000 --epochs 12 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states"
COMMON="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --hist-mask 0.15 --mask-aux 1.0"
echo "PILOT armed (B nn-190 -> GPU 0 after nn-185 + polish, control nn-191 -> GPU 1 after nn-186)" >> runs/s19_markers.log
(
  # the key_mix code is pushed only after gen-15's last launch (the polish pair) -> B also waits for it
  until { done_run nn-185 && grep -q "self.key_mix" src/avito/nn.py && free_twice 0; } || [ "$(date +%s)" -ge "$LATEST_B" ]; do sleep 120; done
  if [ "$(date +%s)" -lt "$LATEST_B" ] && grep -q "self.key_mix" src/avito/nn.py && [ ! -e runs/nn-190 ]; then
    echo "PILOT nn-190 (design B) started on GPU 0" >> runs/s19_markers.log
    CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $P --i2v-dir runs/multi_tables --cross-layers 4 --hist-layers 4 --d 192 $COMMON --interleave --key-mix --num-emb 8 --user-tokens 4 --seed 2002 --out runs/nn-190 > runs/nn-190.log 2>&1
  else
    echo "PILOT nn-190 NOT started (time limit, no key_mix code, or dir exists)" >> runs/s19_markers.log
  fi
) &
(
  # nn-186 started (its dir exists) and GPU 1 empty again = nn-186 finished or crashed; either way GPU 1 is ours
  until { [ -e runs/nn-186 ] && done_run nn-183 && done_run nn-184 && free_twice 1; } || [ "$(date +%s)" -ge "$LATEST_C" ]; do sleep 120; done
  if [ "$(date +%s)" -lt "$LATEST_C" ] && [ ! -e runs/nn-191 ]; then
    echo "PILOT nn-191 (control) started on GPU 1" >> runs/s19_markers.log
    CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/train_nn.py $ALL $P --i2v-dir runs/i2v_tables --cross-layers 4 --hist-layers 3 --d 192 $COMMON --seed 2001 --out runs/nn-191 > runs/nn-191.log 2>&1
  else
    echo "PILOT nn-191 NOT started (time limit or dir exists)" >> runs/s19_markers.log
  fi
) &
wait
echo PILOT_DONE >> runs/s19_markers.log
