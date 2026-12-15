# Kaggle GPU (T4 x2, fp16) k08: teacher-2 recomputed here (nn-55 + nn-56 relevance logits on the 8 compact train
# chunks, private dataset avito-teachers), then two 3-epoch students of the nn-60 recipe (2 + 1, item tower 4× / 3,
# cross-head 2, distillation weight 2, seed 2): GPU 0 = the T4 reference, GPU 1 = + decoupled SSL (--hist-mask 0.15
# --mask-aux 1.0 --mask-separate): does decoupling fix SSL for the small student (coupled SSL: nn-64w −0.0042)?
# 3 epochs (not 4) to stay inside the 4.78 GPU-h left this week (a 4-epoch small run took ≈ 2.6–3.3 h on a T4).
set -euxo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
SPLITS=$(for d in data/compact/train_*_*; do printf -- "--score-split %s " "$d"; done)
CHUNKS=$(for d in data/compact/train_*_*; do printf -- "--split %s " "$d"; done)
mkdir -p /kaggle/working/runs
CUDA_VISIBLE_DEVICES=0 python scripts/rescore_nn.py --run runs/nn-55 --skip-test --batch-size 128 $SPLITS --out runs/nn-55-oof > /kaggle/working/rescore-nn-55.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python scripts/rescore_nn.py --run runs/nn-56 --skip-test --batch-size 128 $SPLITS --out runs/nn-56-oof > /kaggle/working/rescore-nn-56.log 2>&1 &
wait
python scripts/make_teacher.py $CHUNKS --run runs/nn-55-oof --run runs/nn-56-oof --out runs/teacher2 > /kaggle/working/teacher2.log 2>&1
COMMON="--epochs 3 --eval-every 8000 --hist-layers 1 --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --seed 2 --ema 0.999 --amp fp16 --prefetch --max-minutes 200 --distill runs/teacher2 --distill-form softmax --distill-weight 2.0"
CUDA_VISIBLE_DEVICES=0 python scripts/train_nn.py $TRAIN $COMMON --out /kaggle/working/runs/k08-ref > /kaggle/working/k08-ref.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python scripts/train_nn.py $TRAIN $COMMON --hist-mask 0.15 --mask-aux 1.0 --mask-separate --out /kaggle/working/runs/k08-dssl > /kaggle/working/k08-dssl.log 2>&1 &
wait
tail -n 3 /kaggle/working/k08-*.log
