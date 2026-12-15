#!/bin/bash
# Этап 0: кэши входов из сырых данных data/competition.
#   bash repro_096/0_caches.sh [base|lists|pack|h2|h3|gn]   (без аргумента — всё по порядку)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
PY="$PYBIN"; PYI="$PYBIN -I"
mkdir -p data/cache/{HEUR,H2F,H3F,GBF,GN,IV}

base() {   # агрегаты, кэши b1 (val, test) и b1_full (весь train), отбор лент train со случайным порядком показа, таблицы: ~40 мин CPU
  run bash pipeline/run_all.sh 0
  run bash pipeline/run_all.sh 1
  run bash pipeline/run_all.sh 4                               # H32, истории train (E213), совместные появления, ко-ретривал, эхо f5 для val и test
}
lists() {  # списки лент всего train и счётчики по ним — входы табличных признаков и загрузчика данных ранкера
  run $PYI analysis/E071_select2.py                            # runs/064_random_train/select2.parquet: вероятность «лента со случайным порядком»
  run $PYI analysis/E236_pkg_feats.py feeds                    # data/cache/E236/tr_lists.parquet: 10 % лент train и отложенные
  run $PYI analysis/E236_pkg_feats.py h32                      # h32_train.parquet и h32_{val,test}.parquet (val и test пишет только этот вызов)
  run env E236_SET=all $PYI analysis/E236_pkg_feats.py feeds   # tr_lists_all.parquet: все ленты train
  run env E236_SET=all $PYI analysis/E236_pkg_feats.py h32     # h32_train_all.parquet (пик памяти ~40 ГБ; предел DuckDB — переменная E236_MEM)
  run env E236_SET=all $PYI analysis/E236_pkg_feats.py cooc    # cooc_train_all.parquet
  run $PYI trank/build_pos.py b1_full_train                    # позиции показа train (вспомогательная голова ранкера)
}
pack() {   # табличные признаки pack и их версии, где таблицы у строк train так же устарели, как у val и test
  run $PY nextrec_bench/build_pack.py b1_full_train b1_val b1_test                              # data/cache/HEUR/pack_*.npy
  run env PACK_WIN=12 $PY nextrec_bench/build_pack_lag.py b1_val b1_test b1_full_train          # packlag12_*.npy и группа h3_lg12
  run $PY nextrec_bench/build_cooc_lag.py b1_val b1_test b1_full_train                          # packlag12c_*.npy
}
h2() {     # 202 эвристики heur2 из самой ленты; GPU; для всего train ~95 ГБ на диске
  run $PY nextrec_bench/blend7/store.py val test               # data/cache/GBF/all_b1_{val,test}.npy, names.json
  run $PY nextrec_bench/sweep/build_h2.py                      # data/cache/H2F/h2_b1_{val,test}.npy, names.json
  run $PY nextrec_bench/sweep/build_h2_A.py                    # data/cache/H2F/h2_b1_full_train.npy
}
h3() {     # эхо f5 (группа h3_ec) и соседи эха (h3_en — вход широких сетей; GPU)
  run $PYI nextrec_bench/h3/build_ec.py build b1_val b1_test b1_full_train
  run $PYI nextrec_bench/h3/build_en.py b1_val b1_test
  run env EN_WORKERS=8 $PYI nextrec_bench/h3/build_en.py b1_full_train
}
gn() {     # выборка графового блока: до 8 держателей кандидата из графа train с отставанием
  run $PY trank/build_iv.py hist b1_full_train b1_val b1_test
  run $PY trank/build_gn.py index
  run $PY trank/build_gn.py export b1_full_train b1_val b1_test
}
for st in ${@:-base lists pack h2 h3 gn}; do echo "== этап 0: $st  $(date '+%F %H:%M')"; $st; done
