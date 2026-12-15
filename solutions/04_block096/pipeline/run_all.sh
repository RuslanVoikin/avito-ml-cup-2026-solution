#!/bin/bash
# Базовые кэши, ранние сети, их дообучения и смесь сабмитов 026 / 027 / 028 — на них опирается пакет 046.
# Время дано для RTX 5070 Ti 16 ГБ, 121 ГБ RAM, 24 CPU. Шаги 2 и 3 — около 15 ч GPU.
# Шаги можно запускать по одному: bash pipeline/run_all.sh STEP (0…5); без аргумента идут все.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python} -I"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p logs/runs

# Повтор при сбое GPU (cudaErrorLaunchTimeout бывал на длинных прогонах; повторный запуск проходит)
retry() { local k; for k in 1 2 3; do "$@" && return 0; echo "сбой, попытка $k: $*" >&2; sleep 30; done; return 1; }

step0() {  # данные и кэши, ~30 мин
  # data/competition — распакованный competition.zip, data/raw/sample_submission.parquet — шаблон сабмита
  $PY pipeline/portal_build.py --stage full          # агрегаты train/val/test (DuckDB)
  $PY pipeline/portal_build.py --stage flat          # data/cache/portal/flat_{val,test,train}.parquet
  $PY pipeline/E036_prepare.py              # data/cache/b1/{val,train}: ключи, эмбеддинги, история
  $PY pipeline/E041_prepare.py              # … плюс f1–f5, категории, источники событий
  $PY pipeline/E041_prepare.py --test       # data/cache/b1/test
  $PY pipeline/E046_prepare.py              # data/cache/b1_full/train — весь train (21 ГБ, ~15 мин); аргументов нет
}

step1() {  # отбор лент train со случайным порядком показа, ~3 мин
  $PY pipeline/E063_random_feeds.py         # runs/063_random_feeds/feeds.parquet: связь pos с f1–f5 на ленту
  $PY pipeline/E063_composition.py          # P(val) по составу ленты
  $PY pipeline/E064_select.py               # runs/064_random_train/{select,val_day}.parquet: апостериорная post_* по половинам A/B
  $PY pipeline/E064_step3_sets.py           # step3_*.parquet (нужны для кэша s3 и списков O)
  $PY pipeline/E064_prepare.py --feeds runs/064_random_train/step3_all.parquet --base-mod 5 --out data/cache/E064/s3
  $PY pipeline/E064_ft_sets.py              # runs/064_random_train/ft_{A,B}_{R,O}.parquet: верхние 100 тыс. лент, вес post
}

# Каждый шаг обучения выбирает одно из трёх: выходы, которые читают следующие шаги, уже есть — пропуск; есть model.pt — только
# вывод из него (те же файлы, строки и типы), без обучения; иначе обучение (оно же пишет model.pt). Переобучить — удалить model.pt.
base() {  # base SCRIPT ROOT TAG SEED BUDGET [extra...]
  local script=$1 root=$2 tag=$3 s=$4 budget=$5; shift 5
  local d="$root/${tag}_s$s"
  # val_pred — для средних E041_mean; model.pt — старт дообучений step3 и bench/ft.py (E049, E047), test_pred — из него в step2
  [ -f "$d/val_pred.parquet" ] && [ -f "$d/model.pt" ] && return 0
  if [ -f "$d/model.pt" ]; then
    echo "$d: есть model.pt — обучение пропущено, val_pred.parquet из чекпойнта"
    retry $PY pipeline/$script predict-val --run "$d" > "logs/runs/${tag}_s$s.predict.log" 2>&1
  else
    retry $PY pipeline/$script train --level 2 --epochs 8 --seed "$s" --train-cache data/cache/b1_full --train-mod 1 \
      --no-holdout-train --emb-cpu --max-min 0 --root "$root" --tag "$tag" ${budget:+--budget $budget} "$@" > "logs/runs/${tag}_s$s.log" 2>&1
  fi
}

ptest() {  # ptest SCRIPT RUN: test_pred.parquet из RUN/model.pt; пропуск, если test_pred новее model.pt (уже посчитан из этого чекпойнта)
  [ "$2/test_pred.parquet" -nt "$2/model.pt" ] && return 0
  $PY pipeline/$1 predict-test --run "$2"
}

step2() {  # 4 полные базы × 2 seed на всём train, 8 эпох: ~49 мин, 68 мин, 2.4 ч, 2.5 ч на seed
  for s in 0 1; do
    base E046_nn.py runs/046_full       full       $s ""                                          # E046: L2
    base E047_nn.py runs/047_full_pair  fullpair8  $s 24000 --pair 8                              # E047: + попарная сеть
    base E048_nn.py runs/048_profile    fullk1pair $s 14000 --pair 8 --shape conv --conv-k 1      # E049: + сеть на пару по всей истории
    base E118_nn.py runs/118_full_mix   fullmix    $s 11000 --pair 8 --shape conv --conv-k 1 --loss mix --lam 0.065  # база FMR
  done
  for s in 0 1; do
    ptest E046_nn.py runs/046_full/full_s$s
    ptest E047_nn.py runs/047_full_pair/fullpair8_s$s
    ptest E048_nn.py runs/048_profile/fullk1pair_s$s
  done
  $PY pipeline/E041_mean.py runs/046_full/full_mean runs/046_full/full_s0 runs/046_full/full_s1
  $PY pipeline/E041_mean.py runs/047_full_pair/fullpair8_mean runs/047_full_pair/fullpair8_s0 runs/047_full_pair/fullpair8_s1
  $PY pipeline/E041_mean.py runs/048_profile/fullk1pair_mean runs/048_profile/fullk1pair_s0 runs/048_profile/fullk1pair_s1
}

# Дообучение: 100 тыс. найденных лент своей половины, 2 эпохи, шаг ×0.1, вес ленты post.
# Половина A — отбор лент по 22.09, оценка на 24.09; B — наоборот. Теги: _A_s0 — старт seed 0, _A_s1 — seed 1, _B_s0 — seed 1, _B_s1 — seed 0.
# Выбор из трёх, как в base(): есть val_pred и test_pred (их читают средние E041_mean и pipeline/blend.py) — пропуск; есть model.pt —
# тот же вызов с --predict-only (вывод без обучения); иначе дообучение.
ft() {  # ft SCRIPT INIT_DIR INIT_TAG OUT_TAG BUDGET [extra...]
  local script=$1 idir=$2 itag=$3 otag=$4 budget=$5; shift 5
  local extra=("$@") h init k tag d args
  local odir=runs/064_random_train; [ "$script" = E118_ft.py ] && odir=runs/118_full_mix   # каталог выхода задан в скрипте (OUT)
  for spec in "A 0 0" "B 1 0" "A 1 1" "B 0 1"; do
    read -r h init k <<< "$spec"; tag="${otag}_${h}_s$k"; d="$odir/$tag"
    args=(--cache data/cache/E064/s3 --emb-cpu ${budget:+--budget $budget} --list runs/064_random_train/ft_${h}_R.parquet
      --half "$h" --seed "$init" --epochs 2 --eval-every 1000 --init "$idir/${itag}_s$init/model.pt" --lr-mult 0.1 --tag "$tag" --test "${extra[@]}")
    if [ -f "$d/val_pred.parquet" ] && [ -f "$d/test_pred.parquet" ]; then
      continue
    elif [ -f "$d/model.pt" ]; then
      echo "$d: есть model.pt — дообучение пропущено, val_pred и test_pred из чекпойнта"
      retry $PY pipeline/$script "${args[@]}" --predict-only > "logs/runs/$tag.predict.log" 2>&1
    else
      retry $PY pipeline/$script "${args[@]}" > "logs/runs/$tag.log" 2>&1
    fi
  done
}

step3() {  # дообучения, 1–3 мин на прогон
  ft E064_nn.py runs/046_full      full       FTRlr0.1 ""                                  # E068
  ft E064_nn.py runs/047_full_pair fullpair8  F47R     24000                               # E069
  ft E064_nn.py runs/048_profile   fullk1pair F49R     14000                               # E070
  ft E118_ft.py runs/118_full_mix  fullmix    FMR      11000 --loss mix --lam 0.065        # FMR
  R=runs/064_random_train
  for a in "FTRlr0.1 FTR" "F47R F47R" "F49R F49R"; do set -- $a
    $PY pipeline/E041_mean.py $R/$2_mean $R/$1_A_s0 $R/$1_A_s1 $R/$1_B_s0 $R/$1_B_s1
  done
  R=runs/118_full_mix
  $PY pipeline/E041_mean.py $R/FMR_mean $R/FMR_A_s0 $R/FMR_A_s1 $R/FMR_B_s0 $R/FMR_B_s1
}

step4() {  # признаки рук смеси, ~2 мин
  $PY pipeline/E132_others.py build valx testx   # H32: data/cache/E132/pack_{valx,testx}.parquet
  $PY pipeline/E213_build.py                     # последовательности историй train: data/cache/E213
  $PY pipeline/E213_cooc.py --var a              # таблица совместных появлений: runs/213_cooc2/a_*.parquet
  $PY pipeline/E179_coret.py build               # ко-ретривал: data/cache/E179/{nhx,nh,nx}.parquet
  $PY pipeline/E179_coret.py feat                # data/cache/E179/feat_{val,test}.parquet
  $PY pipeline/E140_f5_drift.py build            # эхо f5: data/cache/E140/f5_{val,test}.parquet
}

step5() {  # смесь и сабмиты, ~30 с
  $PY pipeline/blend.py --submit                 # runs/final/*, submissions/final_{027_pack,028_grey_pack,026_grey_h32}.parquet
}

if [ $# -gt 0 ]; then "step$1"; else for i in 0 1 2 3 4 5; do "step$i"; done; fi
