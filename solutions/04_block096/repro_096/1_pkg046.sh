#!/bin/bash
# Этап 1: пакет 046 — первое слагаемое формулы 096.
#   bash repro_096/1_pkg046.sh [members|gnets|build]   (без аргумента — всё по порядку)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
PYI="$PYBIN -I"
G=$ROOT/runs/GF_full_g; G2=$ROOT/runs/GF2_e047; FT=$ROOT/runs/bench/ft; L=$ROOT/logs/pkg046
GKW='{"histctx":true,"uh":true,"res":true,"cgraph":true,"sres":true}'     # настройки сети G обоих семейств

members() {  # 4 вида сетей × 2 сида на всём train (8 эпох), их дообучения на случайных лентах, смесь 026–028: ~15 ч GPU
  run bash pipeline/run_all.sh 2
  run bash pipeline/run_all.sh 3
  run bash pipeline/run_all.sh 5                 # runs/final — на него опирается bench/core
}
# gstep ВЫХОД "ЧЕКПОЙНТЫ" ЛОГ КОМАНДА…  — шаг сети G в три ветки:
#   1) в ВЫХОД уже есть val_pred.parquet и test_pred.parquet (их читают средние и сборка) → пропуск;
#   2) есть все ЧЕКПОЙНТЫ (итоговые веса) → та же КОМАНДА без обучения: скрипт сам видит чекпойнт и пишет только предсказания
#      (лог — <ЛОГ>.predict.log, лог обучения не затирается);
#   3) иначе — обучение (лог ЛОГ); дообучения bench/ft.py обучают только прогоны без своего чекпойнта.
FT_CK="model_A_s0.pt model_B_s1.pt model_A_s1.pt model_B_s0.pt"   # чекпойнты четырёх прогонов дообучения (--starts 2)
gstep() {
  local out=$1 cks=$2 log=$3 f all=1; shift 3
  if [ -f $out/val_pred.parquet ] && [ -f $out/test_pred.parquet ]; then echo "= готово, пропуск: $out"; return 0; fi
  for f in $cks; do [ -f $out/$f ] || all=0; done
  if [ $all = 1 ]; then echo "= чекпойнт есть, только предсказания: $out"; job ${log%.log}.predict.log "$@"; else job $log "$@"; fi
}
gnets() {    # сети G: по две базы на всём train (~2.7 ч и ~1.4 ч на сид) и дообучения (4–8 мин каждое)
  run $PYI repro_096/make_last_mask.py           # data/cache/{val,test}_last_mask.parquet
  mkdir -p $G/base $G2/base
  # если база упала на GPU, ту же команду можно повторить с меньшим --budget (12000 / 20000): продолжит с последней эпохи, математика та же
  for s in 0 1; do
    gstep $G/base/gfull_s$s model.pt $L/gfull_s$s.log $PYI experiments/GF_full_g/code/gf_train.py train --seed $s --root $G/base --tag gfull --budget 14000 --g-kwargs "$GKW"
  done
  gstep $FT/GF_ft_o0   "$FT_CK" $L/GF_ft_o0.log   $PYI experiments/GF_full_g/code/gf_ft.py --name GF_ft_o0 --seed-offset 0
  gstep $FT/GF_ft_o100 "$FT_CK" $L/GF_ft_o100.log $PYI experiments/GF_full_g/code/gf_ft.py --name GF_ft_o100 --seed-offset 100
  run $PYI pipeline/E041_mean.py $G/ft_mean2 $FT/GF_ft_o0 $FT/GF_ft_o100
  gstep $FT/GF2_ctrl47_o0 "$FT_CK" $L/GF2_ctrl47_o0.log $PYI experiments/GF2_e047/code/ctrl47_ft.py --name GF2_ctrl47_o0 --seed-offset 0 --family E069
  for s in 0 1; do
    gstep $G2/base/g47_s$s model.pt $L/g47_s$s.log $PYI experiments/GF2_e047/code/g47_train.py train --seed $s --root $G2/base --tag g47 --budget 24000 --g-kwargs "$GKW"
  done
  run $PYI pipeline/E041_mean.py $G2/base/g47_mean $G2/base/g47_s0 $G2/base/g47_s1
  gstep $FT/GF2_ft47_o0 "$FT_CK" $L/GF2_ft47_o0.log $PYI experiments/GF2_e047/code/g47_ft.py --name GF2_ft47_o0 --seed-offset 0
}
build() {    # 1 мин CPU (первый вызов строит кэш базы runs/bench/base): веса участников (NNLS с подгонкой по дням val), H32, совместные появления, ко-ретривал, эхо f5
  run env REPRO_NO_CONTROLS=1 $PYI experiments/GF2_e047/code/build_probe.py --set nnls --variant grey --out $G2/build_046
  run mkdir -p $ROOT/runs/GF4_merge/pkg/046
  run cp $G2/build_046/val.parquet $G2/build_046/test.parquet $ROOT/runs/GF4_merge/pkg/046/
}
for st in ${@:-members gnets build}; do echo "== этап 1: $st  $(date '+%F %H:%M')"; $st; done
