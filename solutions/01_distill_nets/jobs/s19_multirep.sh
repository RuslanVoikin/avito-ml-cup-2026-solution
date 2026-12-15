#!/bin/bash
# Multi-vector replication (round-11 branch V; launched only if the honest snapshots give nn-184 - nn-183 >= +0.0008):
# one more same-seed pair with teacher-15 and the gen-15 student recipe, seed 1101:
#   nn-192 = multi-vector student (runs/multi_tables: item2vec 64 + audience 128)  -> GPU 0 after the pilot's design-B run
#   nn-193 = base student (runs/i2v_tables)                                         -> GPU 1 after the pilot's control run
# Each lane starts once the pilot has written its start / not-started marker for that GPU and the GPU is free for two checks
# 5 min apart. Named jobs/s19_* so that scripts/night_finalize.sh waits for it. Read-out: mean of the two pairs (nn-184 -
# nn-183, nn-192 - nn-193) >= +0.0011 -> adopt multi-vectors for the next main-lineage students (round 11).
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LATEST=$(date -d "2026-11-14 04:00 UTC" +%s)   # no 6-h run starts after this
gpu_free() { [ "$(nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader | wc -l)" = 0 ]; }
free_twice() { gpu_free "$1" && sleep 300 && gpu_free "$1"; }
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
K="--amp fp16 --ema 0.999 --distill runs/teacher15 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 12 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states"
COMMON="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --hist-mask 0.15 --mask-aux 1.0"
echo "MULTIREP armed (nn-192 multi -> GPU 0 after nn-190, nn-193 base -> GPU 1 after nn-191)" >> runs/s19_markers.log
lane() {  # lane <gpu> <pilot run> <out> <tables>
  gpu=$1; pilot=$2; out=$3; tables=$4
  until { grep -q "^PILOT $pilot" runs/s19_markers.log && free_twice "$gpu"; } || [ "$(date +%s)" -ge "$LATEST" ]; do sleep 120; done
  if [ "$(date +%s)" -lt "$LATEST" ] && [ ! -e "runs/$out" ]; then
    echo "MULTIREP $out ($tables) started on GPU $gpu" >> runs/s19_markers.log
    CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -I scripts/train_nn.py $ALL $K --i2v-dir "runs/$tables" --cross-layers 4 --hist-layers 3 --d 192 $COMMON --seed 1101 --out "runs/$out" > "runs/$out.log" 2>&1
  else
    echo "MULTIREP $out NOT started (time limit or dir exists)" >> runs/s19_markers.log
  fi
}
LATEST3=$(date -d "2026-11-14 08:00 UTC" +%s)
small_view() {  # GPU 0 after nn-192: nn-194 = nn-184's exact recipe + the small-audience view (candidates whose item has
  # 1-4 audience events, leak-free corpus, scripts/build_audience.py --drop-shown), seed 1001 = the same-seed pair of
  # nn-184: the only difference is the extra view. Needs runs/AUDSMALL_GO (set after the train-vs-val leak check), all ten
  # candidate-only tables and the multi-view GpuSplit (comma list of --i2v-dir tables).
  until { grep -q "^MULTIREP nn-192" runs/s19_markers.log && free_twice 0; } || [ "$(date +%s)" -ge "$LATEST3" ]; do sleep 120; done
  if [ "$(date +%s)" -lt "$LATEST3" ] && [ -f runs/AUDSMALL_GO ] && [ "$(ls runs/aud_small_tables/*_i2v.npz 2>/dev/null | wc -l)" = 10 ] \
     && grep -q "i2v_views" src/avito/nn.py && [ ! -e runs/nn-194 ]; then
    echo "MULTIREP nn-194 (multi + small audiences, seed 1001) started on GPU 0" >> runs/s19_markers.log
    CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $K --i2v-dir runs/multi_tables,runs/aud_small_tables --cross-layers 4 --hist-layers 3 --d 192 $COMMON --seed 1001 --out runs/nn-194 > runs/nn-194.log 2>&1
  else
    echo "MULTIREP nn-194 NOT started (no GO flag / tables / multi-view code, time limit or dir exists)" >> runs/s19_markers.log
  fi
}
( lane 0 nn-190 nn-192 multi_tables; small_view ) &
lane 1 nn-191 nn-193 i2v_tables &
wait
echo MULTIREP_DONE >> runs/s19_markers.log
