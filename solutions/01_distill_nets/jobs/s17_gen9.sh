# Session 17 (2026-11-08): generation 9 = the SSL generation: SSL-heavy blends transfer better to
# the test period, although val shows
# only +0.0002 after the post terms (+0.0011 before them).
# teacher-9 = z-avg of blend-27-ssl7's members: nn-137 / 138 / 141 / 146 / 148 / 150 / 152.
# Students (all 4+3 + decoupled fp16 SSL, --end-bias, KD w 2, 16 ep, --fast, --snap-evals 6 = honest snapshots):
#   GPU 0: nn-154 standard SSL (seed 101) + nn-155 stronger SSL (hist-mask 0.25, mask-aux 2.0; seed 102)
#   GPU 1: nn-156 standard SSL (seed 103) + nn-157 d 192 SSL (seed 104)
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "^BOOT_EXIT=0" runs/build_all.log 2>/dev/null; do sleep 30; done
until [ -f runs/UPLOAD_DONE ]; do sleep 30; done
SPLITS=$(for d in data/compact/train_*_*; do printf -- "--score-split %s " "$d"; done)
lane() { gpu=$1; shift; for r in "$@"; do CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -I scripts/rescore_nn.py --run runs/$r --skip-test $SPLITS --out runs/$r-tr > runs/$r-tr.log 2>&1; echo "RESCORED $r $(grep -o '"val": [0-9.]*' runs/$r-tr/run.json | head -1)"; done; }
lane 0 nn-137 nn-141 &
lane 0 nn-150 nn-152 &
lane 1 nn-138 nn-146 &
lane 1 nn-148 &
wait
CHUNKS=$(for d in data/compact/train_*_*; do printf -- "--split %s " "$d"; done)
RUNS=$(for r in nn-137 nn-138 nn-141 nn-146 nn-148 nn-150 nn-152; do printf -- "--run runs/%s-tr " "$r"; done)
.venv/bin/python -I scripts/make_teacher.py $CHUNKS $RUNS --out runs/teacher9 > runs/teacher9.log 2>&1
echo TEACHER9_DONE
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
K="--amp fp16 --ema 0.999 --distill runs/teacher9 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 16 --fast --end-bias --snap-evals 6"
ARCH="--cross-layers 4 --hist-layers 3 --fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2"
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $K $ARCH --hist-mask 0.15 --mask-aux 1.0 --seed 101 --out runs/nn-154 > runs/nn-154.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $K $ARCH --hist-mask 0.25 --mask-aux 2.0 --seed 102 --out runs/nn-155 > runs/nn-155.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/train_nn.py $ALL $K $ARCH --hist-mask 0.15 --mask-aux 1.0 --seed 103 --out runs/nn-156 > runs/nn-156.log 2>&1 &
# nn-157 = d 192 SSL; if it dies (e.g. GPU memory next to nn-156), a standard SSL seed 104 takes the slot as nn-157s
( CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/train_nn.py $ALL $K $ARCH --hist-mask 0.15 --mask-aux 1.0 --d 192 --seed 104 --out runs/nn-157 > runs/nn-157.log 2>&1 \
  || CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/train_nn.py $ALL $K $ARCH --hist-mask 0.15 --mask-aux 1.0 --seed 104 --out runs/nn-157s > runs/nn-157s.log 2>&1 ) &
wait
echo GEN9_DONE
