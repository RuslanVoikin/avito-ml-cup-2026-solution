# Session 8 night (CPU next to the GPU runs): boost the GBDT from the NN (init_score = s * z(teacher-2) per feed,
# in-sample teacher logits on train, the same two models' val / test scores at prediction), so the trees learn
# corrections of the NN instead of a separate ranking: a linear teacher-2 + a * GBDT(r1-c1-c1-noleak, M > 20) adds
# ~0 on val (0.38877 -> 0.38894 at a 0.3). Same chunk / features as the plain GBDT (chunk 1, v2 + c1, no leak_later).
set -x
source scripts/remote_env.sh
export AVITO_THREADS=6 POLARS_MAX_THREADS=6 PYTHONUNBUFFERED=1
C="--train data/compact/train_064_127 --extra c1 --drop leak_later --init-teacher runs/teacher2"
nice -n 10 .venv/bin/python -I scripts/train_lgb.py $C --init-scale ${SCALE:-1.0} ${EXTRA:-} --param num_threads=6 --out runs/lgbr-s${TAG:-1} > runs/lgbr-s${TAG:-1}.log 2>&1
echo GRES${TAG:-1}_DONE
