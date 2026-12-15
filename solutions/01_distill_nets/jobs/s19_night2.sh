#!/bin/bash
# Night queue v2 (2026-11-13 ~12:05 UTC: only runs that test new information; the lineage-B pilot and
# the wide nn-186 were stopped to save ~$15 of box time):
#   GPU 1 now (as a concurrent pair, like nn-183 / nn-184): multi-vector replication, seed 1101, teacher-15
#     nn-192 = multi tables (item2vec + audience)      nn-193 = item2vec tables only
#   GPU 0 after the deep nn-185 and the polish pair nn-188 / nn-189 (tail script):
#     nn-194 = nn-184's recipe + the leak-free small-audience view (candidates with 1-4 audience events), seed 1001
#              = the same-seed pair of nn-184 (only the extra view differs)
# Read-out: mean of the pairs (nn-184 - nn-183, nn-192 - nn-193) >= +0.0011 -> multi-vector students for the main line;
# nn-194 - nn-184 >= +0.0008 -> the small-audience view joins them.
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LATEST=$(date -d "2026-11-14 03:00 UTC" +%s)
done_run() { python3 -c "import json,sys; sys.exit(0 if json.load(open('runs/$1/run.json')).get('snap_val') else 1)" 2>/dev/null; }
gpu_free() { [ "$(nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader | wc -l)" = 0 ]; }
free_twice() { gpu_free "$1" && sleep 300 && gpu_free "$1"; }
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
K="--amp fp16 --ema 0.999 --distill runs/teacher15 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 12 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states"
COMMON="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --hist-mask 0.15 --mask-aux 1.0"
student() {  # student <gpu> <out> <tables> <seed>
  echo "NIGHT2 $2 ($3, seed $4) started on GPU $1" >> runs/s19_markers.log
  CUDA_VISIBLE_DEVICES=$1 .venv/bin/python -I scripts/train_nn.py $ALL $K --i2v-dir "$3" --cross-layers 4 --hist-layers 3 --d 192 $COMMON --seed "$4" --out "runs/$2" > "runs/$2.log" 2>&1
}
echo "NIGHT2 armed (GPU 1: nn-192 / nn-193 now; GPU 0: nn-194 after nn-185 + polish)" >> runs/s19_markers.log
[ -e runs/nn-192 ] || student 1 nn-192 runs/multi_tables 1101 &
sleep 60
[ -e runs/nn-193 ] || student 1 nn-193 runs/i2v_tables 1101 &
(
  until { done_run nn-185 && free_twice 0; } || [ "$(date +%s)" -ge "$LATEST" ]; do sleep 120; done
  if [ "$(date +%s)" -lt "$LATEST" ] && [ -f runs/AUDSMALL_GO ] && [ ! -e runs/nn-194 ]; then
    student 0 nn-194 runs/multi_tables,runs/aud_small_tables 1001
  else
    echo "NIGHT2 nn-194 NOT started (time limit, no GO flag or dir exists)" >> runs/s19_markers.log
  fi
) &
wait
echo NIGHT2_DONE >> runs/s19_markers.log
