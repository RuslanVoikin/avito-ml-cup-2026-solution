# Session 18 (2026-11-10): generation 10 = TEST-PERIOD ADAPTATION.
# teacher-10 = z-avg of blend-27-ssl7's members + nn-157 (best single, 4+3 SSL d 192).
# Students: 12 ep, 4+3 + decoupled fp16 SSL, item tower 4x / 3, cross-head 2, --end-bias, KD w 2, --fast, --snap-evals 6.
#   GPU 0: nn-158 d192 + --ssl-extra val,test (seed 201)   | nn-160 d128 + --ssl-extra val,test + --recency-halflife 5 (seed 202)
#   GPU 1: nn-159 d192 control, no ssl-extra (seed 201)    | nn-161 d128 + --ssl-extra val,test (seed 202)
# Paired: 158 vs 159 = transductive SSL on val / test histories (d192); 160 vs 161 = recency weighting (d128, both adapted).
# Each GPU holds one d192 and one d128 job (≈ 22 GB, like session 17); the extra SSL pass runs its own backward first.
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
lane 1 nn-148 nn-157 &
wait
CHUNKS=$(for d in data/compact/train_*_*; do printf -- "--split %s " "$d"; done)
RUNS=$(for r in nn-137 nn-138 nn-141 nn-146 nn-148 nn-150 nn-152 nn-157; do printf -- "--run runs/%s-tr " "$r"; done)
.venv/bin/python -I scripts/make_teacher.py $CHUNKS $RUNS --out runs/teacher10 > runs/teacher10.log 2>&1
echo TEACHER10_DONE
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
K="--amp fp16 --ema 0.999 --distill runs/teacher10 --distill-form softmax --distill-weight 2.0 --eval-every 8000 --epochs 12 --fast --end-bias --snap-evals 6"
ARCH="--cross-layers 4 --hist-layers 3 --fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --hist-mask 0.15 --mask-aux 1.0"
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $K $ARCH --d 192 --ssl-extra val,test --seed 201 --out runs/nn-158 > runs/nn-158.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I scripts/train_nn.py $ALL $K $ARCH --ssl-extra val,test --recency-halflife 5 --seed 202 --out runs/nn-160 > runs/nn-160.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/train_nn.py $ALL $K $ARCH --d 192 --seed 201 --out runs/nn-159 > runs/nn-159.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/train_nn.py $ALL $K $ARCH --ssl-extra val,test --seed 202 --out runs/nn-161 > runs/nn-161.log 2>&1 &
wait
echo GEN10_DONE
