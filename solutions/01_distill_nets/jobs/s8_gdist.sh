# Session 8 night (CPU next to the GPU runs): RankFormer-style distillation of the NN into the GBDT (the most diverse
# family, corr 0.82 with the NN students, but NDCG only ≈ 0.37 from sparse labels): LightGBM L2 on
# teacher_mix · z(teacher-2 logits) + label_mix · target over chunk 1 (393K feeds; v2 + c1 features, no leak_later),
# early stopping on val_a NDCG. Two mixes in parallel (6 threads each).
set -x
source scripts/remote_env.sh
export AVITO_THREADS=6 POLARS_MAX_THREADS=6
C="--train data/compact/train_064_127 --extra c1 --drop leak_later --teacher runs/teacher2 --teacher-mix 1.0"
nice -n 10 .venv/bin/python -I scripts/train_lgb.py $C --label-mix 1.0 --param num_threads=6 --out runs/lgbd-t1l1 > runs/lgbd-t1l1.log 2>&1 &
nice -n 10 .venv/bin/python -I scripts/train_lgb.py $C --label-mix 0.3 --param num_threads=6 --out runs/lgbd-t1l03 > runs/lgbd-t1l03.log 2>&1 &
wait
echo GDIST_DONE
