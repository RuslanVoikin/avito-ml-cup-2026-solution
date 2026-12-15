# Session 19, phase 3c: MIXED-TEACHER test (blends heavy in
# vector-input students are val-optimistic).
# nn-174 / nn-175 were stopped (killed by pid) to free one slot per GPU. teacher-13m = z-avg of the content-only students
# nn-157 / 158 / 159 / 162 / 163 + the gen-11 vector students nn-165..168 (A-like composition;
# the user's hypothesis: gen-12 / 13 learned from vector-only teachers). Same recipe as gen-13 (12 ep, snap 6 + long 12):
#   GPU 1: nn-177 = teacher-13m + item2vec vectors, seed 601 (pair of nn-173: teacher effect)
#   GPU 0: nn-178 = teacher-13m, NO vectors (content-only), seed 601 (pair of nn-177: vector-input effect)
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CHUNKS=$(for d in data/compact/train_*_*; do printf -- "--split %s " "$d"; done)
RUNS=$(for r in nn-157 nn-158 nn-159 nn-162 nn-163 nn-165 nn-166 nn-167 nn-168; do printf -- "--run runs/%s-tr " "$r"; done)
.venv/bin/python -I scripts/make_teacher.py $CHUNKS $RUNS --out runs/teacher13m > runs/teacher13m.log 2>&1 || { echo TEACHER13M_FAILED >> runs/s19_markers.log; exit 1; }
echo TEACHER13M_DONE >> runs/s19_markers.log
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
K="--amp fp16 --ema 0.999 --distill runs/teacher13m --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 12 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states"
ARCH="--cross-layers 4 --hist-layers 3 --d 192 --fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --hist-mask 0.15 --mask-aux 1.0"
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/train_nn.py $ALL $K $ARCH --i2v-dir runs/i2v_tables --seed 601 --out runs/nn-177 > runs/nn-177.log 2>&1 &
sleep 60
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $K $ARCH --seed 601 --out runs/nn-178 > runs/nn-178.log 2>&1 &
wait
echo GEN13B_DONE >> runs/s19_markers.log
