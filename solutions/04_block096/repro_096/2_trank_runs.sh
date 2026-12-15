#!/bin/bash
# Этап 2: все 44 прогона ранкера блока 096 в порядке зависимостей:
#   сети первых учителей -> T_pool5, предобучение PT_Aw256, плато и остывания 17 сетей формулы, 4 полумодели -> T_oofW.
# Над каждой командой — время исходного прогона и его NDCG на val. Прогоны идут по одному.
# Каждый шаг смотрит на готовые файлы:
#   сеть формулы — есть result.json и скоры val/test: пропуск; есть веса model.pt: train.py считает скоры из них без обучения;
#   иначе обучение;
#   плато, предобучение, учителя и сети учителей нужны только для обучения: шаг идёт, лишь если какой-то сети ниже нужно
#   обучение, а его выхода (ckpt_e<k>.pt, model.pt, учитель .npy) ещё нет.
#   bash repro_096/2_trank_runs.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
PY="$PYBIN"; R=$ROOT/runs/trank; L=$ROOT/logs/trank

have()  { [ -f "$R/$1/model.pt" ]; }                                     # веса прогона
ready() { [ -f "$R/$1/result.json" ] && [ -f "$R/$1/val_pred.parquet" ] && [ -f "$R/$1/test_pred.parquet" ]; }   # скоры сети формулы
tfile() { [ -f "$R/teachers/$1.npy" ]; }                                 # учитель
ckpt()  { [ -f "$R/$1/ckpt_e$2.pt" ]; }                                  # чекпойнт плато для остывания

# t_<сеть>: сеть придётся обучать (весов нет, а они нужны)
t_A_lag12_cd_s0_e8() { ! have A_lag12_cd_s0_e8 && need_T_lag12_s0; }
t_A_lag12_cd_s0_e4() { ! have A_lag12_cd_s0_e4 && need_T_lag12_s0; }
t_A_lag12_cd_s0_e6() { ! have A_lag12_cd_s0_e6 && need_T_lag12_s0; }
t_A_lag12c_cd_s1_e8() { ! have A_lag12c_cd_s1_e8 && need_T_lag12c_s1; }
t_A_lag12c_cd_s1_e4() { ! have A_lag12c_cd_s1_e4 && need_T_lag12c_s1; }
t_A_lag12c_cdTgl_s3_e4() { ! have A_lag12c_cdTgl_s3_e4; }
t_A_lag12c_cdTgl_s1_e4() { ! have A_lag12c_cdTgl_s1_e4; }
t_A_lag12c_cdTgl_s2_e4() { ! have A_lag12c_cdTgl_s2_e4; }
t_A_lag12c_cdTpeg_w256L2_s7_e4() { ! have A_lag12c_cdTpeg_w256L2_s7_e4; }
t_A_lag12c_cdTpeg_w256L2_s14_e4() { ! have A_lag12c_cdTpeg_w256L2_s14_e4; }
t_A_lag12c_cdTpeg_w256L2_s11_e4() { ! have A_lag12c_cdTpeg_w256L2_s11_e4; }
t_A_lag12c_cdTpeg_w256L2_s15_e4() { ! have A_lag12c_cdTpeg_w256L2_s15_e4; }
t_A_lag12c_cdTpeg_w256L2_s16_e4() { ! have A_lag12c_cdTpeg_w256L2_s16_e4; }
t_A_lag12c_cdTpeg_w256L2_s17_e4() { ! have A_lag12c_cdTpeg_w256L2_s17_e4; }
t_A_lag12c_f0of2_w256en_s21() { ! have A_lag12c_f0of2_w256en_s21 && need_T_oofW; }
t_A_lag12c_f1of2_w256en_s21() { ! have A_lag12c_f1of2_w256en_s21 && need_T_oofW; }
t_A_lag12c_f0of2_w256en_s22() { ! have A_lag12c_f0of2_w256en_s22 && need_T_oofW; }
t_A_lag12c_f1of2_w256en_s22() { ! have A_lag12c_f1of2_w256en_s22 && need_T_oofW; }
t_A_lag12c_cdRWgl_s1_e4() { ! have A_lag12c_cdRWgl_s1_e4; }
t_A_lag12c_cdRWgl_s2_e4() { ! have A_lag12c_cdRWgl_s2_e4; }
t_A_lag12c_cdRWgl_s4_e4() { ! have A_lag12c_cdRWgl_s4_e4; }
t_A_lag12c_cdRWgl_s5_e4() { ! have A_lag12c_cdRWgl_s5_e4; }
t_A_lag12c_cdRWgl_s6_e4() { ! have A_lag12c_cdRWgl_s6_e4; }
t_A_lag12c_cdRWgl_s7_e4() { ! have A_lag12c_cdRWgl_s7_e4; }
t_A_lag12c_cdRWgl_s8_e4() { ! have A_lag12c_cdRWgl_s8_e4; }
t_A_lag12c_cdRWgl_s9_e4() { ! have A_lag12c_cdRWgl_s9_e4; }
# need_<учитель>: учителя придётся собрать (файла нет, а ученику нужно обучение)
need_T_lag12_s0() { ! tfile T_lag12_s0 && need_T_pool5; }
need_T_lag12c_s1() { ! tfile T_lag12c_s1 && need_T_pool5; }
need_T_pool5() { ! tfile T_pool5 && { t_A_lag12c_cdTgl_s3_e4 || t_A_lag12c_cdTgl_s1_e4 || t_A_lag12c_cdTgl_s2_e4 || t_A_lag12c_cdTpeg_w256L2_s7_e4 || t_A_lag12c_cdTpeg_w256L2_s14_e4 || t_A_lag12c_cdTpeg_w256L2_s11_e4 || t_A_lag12c_cdTpeg_w256L2_s15_e4 || t_A_lag12c_cdTpeg_w256L2_s16_e4 || t_A_lag12c_cdTpeg_w256L2_s17_e4; }; }
need_T_oofW() { ! tfile T_oofW && { t_A_lag12c_cdRWgl_s1_e4 || t_A_lag12c_cdRWgl_s2_e4 || t_A_lag12c_cdRWgl_s4_e4 || t_A_lag12c_cdRWgl_s5_e4 || t_A_lag12c_cdRWgl_s6_e4 || t_A_lag12c_cdRWgl_s7_e4 || t_A_lag12c_cdRWgl_s8_e4 || t_A_lag12c_cdRWgl_s9_e4; }; }
# p_<плато>: плато придётся обучить (остыванию нужно обучение, а его чекпойнта нет)
p_A_lag12_pl_s0() { { t_A_lag12_cd_s0_e8 && ! ckpt A_lag12_pl_s0 8; } || { t_A_lag12_cd_s0_e4 && ! ckpt A_lag12_pl_s0 4; } || { t_A_lag12_cd_s0_e6 && ! ckpt A_lag12_pl_s0 6; }; }
p_A_lag12c_pl_s1() { { t_A_lag12c_cd_s1_e8 && ! ckpt A_lag12c_pl_s1 8; } || { t_A_lag12c_cd_s1_e4 && ! ckpt A_lag12c_pl_s1 4; }; }
p_A_lag12c_plTgl_s3() { { t_A_lag12c_cdTgl_s3_e4 && ! ckpt A_lag12c_plTgl_s3 4; }; }
p_A_lag12c_plgl_s1() { { t_A_lag12c_cdTgl_s1_e4 && ! ckpt A_lag12c_plgl_s1 4; } || { t_A_lag12c_cdRWgl_s1_e4 && ! ckpt A_lag12c_plgl_s1 4; }; }
p_A_lag12c_plgl_s2() { { t_A_lag12c_cdTgl_s2_e4 && ! ckpt A_lag12c_plgl_s2 4; } || { t_A_lag12c_cdRWgl_s2_e4 && ! ckpt A_lag12c_plgl_s2 4; }; }
p_A_lag12c_plTpeg_w256L2_s7() { { t_A_lag12c_cdTpeg_w256L2_s7_e4 && ! ckpt A_lag12c_plTpeg_w256L2_s7 4; }; }
p_A_lag12c_plTpeg_w256L2_s14() { { t_A_lag12c_cdTpeg_w256L2_s14_e4 && ! ckpt A_lag12c_plTpeg_w256L2_s14 4; }; }
p_A_lag12c_plTpeg_w256L2_s11() { { t_A_lag12c_cdTpeg_w256L2_s11_e4 && ! ckpt A_lag12c_plTpeg_w256L2_s11 4; }; }
p_A_lag12c_plTpeg_w256L2_s15() { { t_A_lag12c_cdTpeg_w256L2_s15_e4 && ! ckpt A_lag12c_plTpeg_w256L2_s15 4; }; }
p_A_lag12c_plTpeg_w256L2_s16() { { t_A_lag12c_cdTpeg_w256L2_s16_e4 && ! ckpt A_lag12c_plTpeg_w256L2_s16 4; }; }
p_A_lag12c_plTpeg_w256L2_s17() { { t_A_lag12c_cdTpeg_w256L2_s17_e4 && ! ckpt A_lag12c_plTpeg_w256L2_s17 4; }; }
p_A_lag12c_plgl_s4() { { t_A_lag12c_cdRWgl_s4_e4 && ! ckpt A_lag12c_plgl_s4 4; }; }
p_A_lag12c_plgl_s5() { { t_A_lag12c_cdRWgl_s5_e4 && ! ckpt A_lag12c_plgl_s5 4; }; }
p_A_lag12c_plgl_s6() { { t_A_lag12c_cdRWgl_s6_e4 && ! ckpt A_lag12c_plgl_s6 4; }; }
p_A_lag12c_plgl_s7() { { t_A_lag12c_cdRWgl_s7_e4 && ! ckpt A_lag12c_plgl_s7 4; }; }
p_A_lag12c_plgl_s8() { { t_A_lag12c_cdRWgl_s8_e4 && ! ckpt A_lag12c_plgl_s8 4; }; }
p_A_lag12c_plgl_s9() { { t_A_lag12c_cdRWgl_s9_e4 && ! ckpt A_lag12c_plgl_s9 4; }; }
# need_PT_Aw256: предобучение нужно, если обучается хоть одно плато широких сетей с его весов
need_PT_Aw256() { ! have PT_Aw256 && { p_A_lag12c_plTpeg_w256L2_s7 || p_A_lag12c_plTpeg_w256L2_s14 || p_A_lag12c_plTpeg_w256L2_s11 || p_A_lag12c_plTpeg_w256L2_s15 || p_A_lag12c_plTpeg_w256L2_s16 || p_A_lag12c_plTpeg_w256L2_s17; }; }

# 178 мин  val 0.39340
p_A_lag12_pl_s0 && job $L/A_lag12_pl_s0.log $PY trank/train.py --name A_lag12_pl_s0 --set DATASET=A --set PACK_TAG=lag12 --set "DENSE=['num', 'sim', 'heur', 'pack', 'h2_d', 'h2_a', 'h2_w', 'h2_s', 'h2_c', 'h2_n', 'h2_r', 'h2_k', 'h2_f', 'h2_ug', 'h2_t', 'h2_ix', 'h3_ec', 'h3_lg12']" --set EPOCHS=8 --set COOL=0 --set EVAL_CAND=32768 --set SAVE_EPOCHS=True --set PREFETCH=12 --set PREP_THREADS=6 --set EMB_RAM=True --set INFER=False
# 30 мин  val 0.39705
t_A_lag12_cd_s0_e8 && job $L/A_lag12_cd_s0_e8.log $PY trank/train.py --name A_lag12_cd_s0_e8 --set DATASET=A --set PREDICT_TEST=True --set PACK_TAG=lag12 --set "DENSE=['num', 'sim', 'heur', 'pack', 'h2_d', 'h2_a', 'h2_w', 'h2_s', 'h2_c', 'h2_n', 'h2_r', 'h2_k', 'h2_f', 'h2_ug', 'h2_t', 'h2_ix', 'h3_ec', 'h3_lg12']" --set EPOCHS=2 --set WARMUP=0 --set COOL=1.0 --set EVAL_CAND=32768 --set "INIT=$R/A_lag12_pl_s0/ckpt_e8.pt" --set PREFETCH=12 --set PREP_THREADS=6 --set EMB_RAM=True --set INFER=False
# 59 мин  val 0.39815
t_A_lag12_cd_s0_e4 && job $L/A_lag12_cd_s0_e4.log $PY trank/train.py --name A_lag12_cd_s0_e4 --set DATASET=A --set PREDICT_TEST=True --set PACK_TAG=lag12 --set "DENSE=['num', 'sim', 'heur', 'pack', 'h2_d', 'h2_a', 'h2_w', 'h2_s', 'h2_c', 'h2_n', 'h2_r', 'h2_k', 'h2_f', 'h2_ug', 'h2_t', 'h2_ix', 'h3_ec', 'h3_lg12']" --set EPOCHS=2 --set WARMUP=0 --set COOL=1.0 --set EVAL_CAND=32768 --set "INIT=$R/A_lag12_pl_s0/ckpt_e4.pt" --set PREFETCH=12 --set PREP_THREADS=6 --set EMB_RAM=True --set INFER=False
# 58 мин  val 0.39743
t_A_lag12_cd_s0_e6 && job $L/A_lag12_cd_s0_e6.log $PY trank/train.py --name A_lag12_cd_s0_e6 --set DATASET=A --set PREDICT_TEST=True --set PACK_TAG=lag12 --set "DENSE=['num', 'sim', 'heur', 'pack', 'h2_d', 'h2_a', 'h2_w', 'h2_s', 'h2_c', 'h2_n', 'h2_r', 'h2_k', 'h2_f', 'h2_ug', 'h2_t', 'h2_ix', 'h3_ec', 'h3_lg12']" --set EPOCHS=2 --set WARMUP=0 --set COOL=1.0 --set EVAL_CAND=32768 --set "INIT=$R/A_lag12_pl_s0/ckpt_e6.pt" --set PREFETCH=12 --set PREP_THREADS=6 --set EMB_RAM=True --set INFER=False
need_T_lag12_s0 && job $L/T_lag12_s0.log $PY trank/teacher.py T_lag12_s0 A_lag12_cd_s0_e8 A_lag12_cd_s0_e4 A_lag12_cd_s0_e6
# 142 мин  val 0.39538
p_A_lag12c_pl_s1 && job $L/A_lag12c_pl_s1.log $PY trank/train.py --name A_lag12c_pl_s1 --set DATASET=A --set PACK_TAG=lag12c --set "DENSE=['num', 'sim', 'heur', 'pack', 'h2_d', 'h2_a', 'h2_w', 'h2_s', 'h2_c', 'h2_n', 'h2_r', 'h2_k', 'h2_f', 'h2_ug', 'h2_t', 'h2_ix', 'h3_ec', 'h3_lg12']" --set EPOCHS=8 --set COOL=0 --set EVAL_CAND=32768 --set SAVE_EPOCHS=True --set PREFETCH=12 --set PREP_THREADS=6 --set EMB_RAM=True --set SEED=1 --set INFER=False
# 46 мин  val 0.39814
t_A_lag12c_cd_s1_e8 && job $L/A_lag12c_cd_s1_e8.log $PY trank/train.py --name A_lag12c_cd_s1_e8 --set DATASET=A --set PREDICT_TEST=True --set PACK_TAG=lag12c --set "DENSE=['num', 'sim', 'heur', 'pack', 'h2_d', 'h2_a', 'h2_w', 'h2_s', 'h2_c', 'h2_n', 'h2_r', 'h2_k', 'h2_f', 'h2_ug', 'h2_t', 'h2_ix', 'h3_ec', 'h3_lg12']" --set EPOCHS=2 --set WARMUP=0 --set COOL=1.0 --set EVAL_CAND=32768 --set "INIT=$R/A_lag12c_pl_s1/ckpt_e8.pt" --set PREFETCH=12 --set PREP_THREADS=6 --set EMB_RAM=True --set SEED=1 --set INFER=False
# 47 мин  val 0.39837
t_A_lag12c_cd_s1_e4 && job $L/A_lag12c_cd_s1_e4.log $PY trank/train.py --name A_lag12c_cd_s1_e4 --set DATASET=A --set PREDICT_TEST=True --set PACK_TAG=lag12c --set "DENSE=['num', 'sim', 'heur', 'pack', 'h2_d', 'h2_a', 'h2_w', 'h2_s', 'h2_c', 'h2_n', 'h2_r', 'h2_k', 'h2_f', 'h2_ug', 'h2_t', 'h2_ix', 'h3_ec', 'h3_lg12']" --set EPOCHS=2 --set WARMUP=0 --set COOL=1.0 --set EVAL_CAND=32768 --set "INIT=$R/A_lag12c_pl_s1/ckpt_e4.pt" --set PREFETCH=12 --set PREP_THREADS=6 --set EMB_RAM=True --set SEED=1 --set INFER=False
need_T_lag12c_s1 && job $L/T_lag12c_s1.log $PY trank/teacher.py T_lag12c_s1 A_lag12c_cd_s1_e8 A_lag12c_cd_s1_e4
need_T_pool5 && job $L/T_pool5.log $PY trank/teacher.py mix T_pool5 T_lag12_s0 T_lag12c_s1
# 56 мин  val 0.39845
p_A_lag12c_plTgl_s3 && job $L/A_lag12c_plTgl_s3.log $PY trank/train.py --name A_lag12c_plTgl_s3 --set DATASET=A --set PACK_TAG=lag12c --set "DENSE=['num', 'sim', 'heur', 'pack', 'h2_d', 'h2_a', 'h2_w', 'h2_s', 'h2_c', 'h2_n', 'h2_r', 'h2_k', 'h2_f', 'h2_ug', 'h2_t', 'h2_ix', 'h3_ec', 'h3_lg12']" --set GN=8 --set GN_LEAN=True --set EPOCHS=4 --set COOL=0 --set "TEACHER=$R/teachers/T_pool5.npy" --set EVAL_CAND=32768 --set SAVE_EPOCHS=True --set PREFETCH=12 --set PREP_THREADS=6 --set EMB_RAM=True --set SEED=3 --set INFER=False
# 29 мин  val 0.40257
ready A_lag12c_cdTgl_s3_e4 || job $L/A_lag12c_cdTgl_s3_e4.log $PY trank/train.py --name A_lag12c_cdTgl_s3_e4 --set DATASET=A --set PREDICT_TEST=True --set PACK_TAG=lag12c --set "DENSE=['num', 'sim', 'heur', 'pack', 'h2_d', 'h2_a', 'h2_w', 'h2_s', 'h2_c', 'h2_n', 'h2_r', 'h2_k', 'h2_f', 'h2_ug', 'h2_t', 'h2_ix', 'h3_ec', 'h3_lg12']" --set GN=8 --set GN_LEAN=True --set EPOCHS=2 --set WARMUP=0 --set COOL=1.0 --set "TEACHER=$R/teachers/T_pool5.npy" --set EVAL_CAND=32768 --set "INIT=$R/A_lag12c_plTgl_s3/ckpt_e4.pt" --set PREFETCH=12 --set PREP_THREADS=6 --set EMB_RAM=True --set SEED=3
# 55 мин  val 0.39521
p_A_lag12c_plgl_s1 && job $L/A_lag12c_plgl_s1.log $PY trank/train.py --name A_lag12c_plgl_s1 --set DATASET=A --set PACK_TAG=lag12c --set "DENSE=['num', 'sim', 'heur', 'pack', 'h2_d', 'h2_a', 'h2_w', 'h2_s', 'h2_c', 'h2_n', 'h2_r', 'h2_k', 'h2_f', 'h2_ug', 'h2_t', 'h2_ix', 'h3_ec', 'h3_lg12']" --set GN=8 --set GN_LEAN=True --set EPOCHS=4 --set COOL=0 --set EVAL_CAND=32768 --set SAVE_EPOCHS=True --set PREFETCH=12 --set PREP_THREADS=6 --set EMB_RAM=True --set SEED=1 --set INFER=False
# 28 мин  val 0.39950
ready A_lag12c_cdTgl_s1_e4 || job $L/A_lag12c_cdTgl_s1_e4.log $PY trank/train.py --name A_lag12c_cdTgl_s1_e4 --set DATASET=A --set PREDICT_TEST=True --set PACK_TAG=lag12c --set "DENSE=['num', 'sim', 'heur', 'pack', 'h2_d', 'h2_a', 'h2_w', 'h2_s', 'h2_c', 'h2_n', 'h2_r', 'h2_k', 'h2_f', 'h2_ug', 'h2_t', 'h2_ix', 'h3_ec', 'h3_lg12']" --set GN=8 --set GN_LEAN=True --set EPOCHS=2 --set WARMUP=0 --set COOL=1.0 --set "TEACHER=$R/teachers/T_pool5.npy" --set EVAL_CAND=32768 --set "INIT=$R/A_lag12c_plgl_s1/ckpt_e4.pt" --set PREFETCH=12 --set PREP_THREADS=6 --set EMB_RAM=True --set SEED=1
# 54 мин  val 0.39591
p_A_lag12c_plgl_s2 && job $L/A_lag12c_plgl_s2.log $PY trank/train.py --name A_lag12c_plgl_s2 --set DATASET=A --set PACK_TAG=lag12c --set "DENSE=['num', 'sim', 'heur', 'pack', 'h2_d', 'h2_a', 'h2_w', 'h2_s', 'h2_c', 'h2_n', 'h2_r', 'h2_k', 'h2_f', 'h2_ug', 'h2_t', 'h2_ix', 'h3_ec', 'h3_lg12']" --set GN=8 --set GN_LEAN=True --set EPOCHS=4 --set COOL=0 --set EVAL_CAND=32768 --set SAVE_EPOCHS=True --set PREFETCH=12 --set PREP_THREADS=6 --set EMB_RAM=True --set SEED=2 --set INFER=False
# 27 мин  val 0.40170
ready A_lag12c_cdTgl_s2_e4 || job $L/A_lag12c_cdTgl_s2_e4.log $PY trank/train.py --name A_lag12c_cdTgl_s2_e4 --set DATASET=A --set PREDICT_TEST=True --set PACK_TAG=lag12c --set "DENSE=['num', 'sim', 'heur', 'pack', 'h2_d', 'h2_a', 'h2_w', 'h2_s', 'h2_c', 'h2_n', 'h2_r', 'h2_k', 'h2_f', 'h2_ug', 'h2_t', 'h2_ix', 'h3_ec', 'h3_lg12']" --set GN=8 --set GN_LEAN=True --set EPOCHS=2 --set WARMUP=0 --set COOL=1.0 --set "TEACHER=$R/teachers/T_pool5.npy" --set EVAL_CAND=32768 --set "INIT=$R/A_lag12c_plgl_s2/ckpt_e4.pt" --set PREFETCH=12 --set PREP_THREADS=6 --set EMB_RAM=True --set SEED=2
# 68 мин  val 0.00000
need_PT_Aw256 && job $L/PT_Aw256.log $PY trank/pretrain.py --name PT_Aw256 --set "DENSE=['num', 'sim', 'heur', 'pack', 'h2_d', 'h2_a', 'h2_w', 'h2_s', 'h2_c', 'h2_n', 'h2_r', 'h2_k', 'h2_f', 'h2_ug', 'h2_t', 'h2_ix', 'h3_ec', 'h3_lg12']" --set DATASET=A --set PREP_THREADS=6 --set PREFETCH=12 --set STEPS=30000 --set WIDTH=256 --set HEADS=8
# 90 мин  val 0.39805
p_A_lag12c_plTpeg_w256L2_s7 && job $L/A_lag12c_plTpeg_w256L2_s7.log $PY trank/train.py --name A_lag12c_plTpeg_w256L2_s7 --set DATASET=A --set PACK_TAG=lag12c --set "DENSE=['num', 'sim', 'heur', 'pack', 'h2_d', 'h2_a', 'h2_w', 'h2_s', 'h2_c', 'h2_n', 'h2_r', 'h2_k', 'h2_f', 'h2_ug', 'h2_t', 'h2_ix', 'h3_ec', 'h3_lg12', 'h3_en']" --set WIDTH=256 --set HEADS=8 --set GN=8 --set GN_LEAN=True --set EPOCHS=4 --set COOL=0 --set "TEACHER=$R/teachers/T_pool5.npy" --set EVAL_CAND=32768 --set SAVE_EPOCHS=True --set "INIT_W=$R/PT_Aw256/model.pt" --set PREFETCH=12 --set PREP_THREADS=6 --set EMB_RAM=True --set SEED=7 --set INFER=False
# 48 мин  val 0.40250
ready A_lag12c_cdTpeg_w256L2_s7_e4 || job $L/A_lag12c_cdTpeg_w256L2_s7_e4.log $PY trank/train.py --name A_lag12c_cdTpeg_w256L2_s7_e4 --set DATASET=A --set PREDICT_TEST=True --set PACK_TAG=lag12c --set "DENSE=['num', 'sim', 'heur', 'pack', 'h2_d', 'h2_a', 'h2_w', 'h2_s', 'h2_c', 'h2_n', 'h2_r', 'h2_k', 'h2_f', 'h2_ug', 'h2_t', 'h2_ix', 'h3_ec', 'h3_lg12', 'h3_en']" --set WIDTH=256 --set HEADS=8 --set GN=8 --set GN_LEAN=True --set EPOCHS=2 --set WARMUP=0 --set COOL=1.0 --set "TEACHER=$R/teachers/T_pool5.npy" --set EVAL_CAND=32768 --set "INIT=$R/A_lag12c_plTpeg_w256L2_s7/ckpt_e4.pt" --set PREFETCH=12 --set PREP_THREADS=6 --set EMB_RAM=True --set SEED=7
# 90 мин  val 0.39809
p_A_lag12c_plTpeg_w256L2_s14 && job $L/A_lag12c_plTpeg_w256L2_s14.log $PY trank/train.py --name A_lag12c_plTpeg_w256L2_s14 --set DATASET=A --set PACK_TAG=lag12c --set "DENSE=['num', 'sim', 'heur', 'pack', 'h2_d', 'h2_a', 'h2_w', 'h2_s', 'h2_c', 'h2_n', 'h2_r', 'h2_k', 'h2_f', 'h2_ug', 'h2_t', 'h2_ix', 'h3_ec', 'h3_lg12', 'h3_en']" --set WIDTH=256 --set HEADS=8 --set GN=8 --set GN_LEAN=True --set EPOCHS=4 --set COOL=0 --set "TEACHER=$R/teachers/T_pool5.npy" --set EVAL_CAND=32768 --set SAVE_EPOCHS=True --set "INIT_W=$R/PT_Aw256/model.pt" --set PREFETCH=12 --set PREP_THREADS=6 --set EMB_RAM=True --set SEED=14 --set INFER=False
# 45 мин  val 0.40180
ready A_lag12c_cdTpeg_w256L2_s14_e4 || job $L/A_lag12c_cdTpeg_w256L2_s14_e4.log $PY trank/train.py --name A_lag12c_cdTpeg_w256L2_s14_e4 --set DATASET=A --set PREDICT_TEST=True --set PACK_TAG=lag12c --set "DENSE=['num', 'sim', 'heur', 'pack', 'h2_d', 'h2_a', 'h2_w', 'h2_s', 'h2_c', 'h2_n', 'h2_r', 'h2_k', 'h2_f', 'h2_ug', 'h2_t', 'h2_ix', 'h3_ec', 'h3_lg12', 'h3_en']" --set WIDTH=256 --set HEADS=8 --set GN=8 --set GN_LEAN=True --set EPOCHS=2 --set WARMUP=0 --set COOL=1.0 --set "TEACHER=$R/teachers/T_pool5.npy" --set EVAL_CAND=32768 --set "INIT=$R/A_lag12c_plTpeg_w256L2_s14/ckpt_e4.pt" --set PREFETCH=12 --set PREP_THREADS=6 --set EMB_RAM=True --set SEED=14
# 88 мин  val 0.39880
p_A_lag12c_plTpeg_w256L2_s11 && job $L/A_lag12c_plTpeg_w256L2_s11.log $PY trank/train.py --name A_lag12c_plTpeg_w256L2_s11 --set DATASET=A --set PACK_TAG=lag12c --set "DENSE=['num', 'sim', 'heur', 'pack', 'h2_d', 'h2_a', 'h2_w', 'h2_s', 'h2_c', 'h2_n', 'h2_r', 'h2_k', 'h2_f', 'h2_ug', 'h2_t', 'h2_ix', 'h3_ec', 'h3_lg12', 'h3_en']" --set WIDTH=256 --set HEADS=8 --set GN=8 --set GN_LEAN=True --set EPOCHS=4 --set COOL=0 --set "TEACHER=$R/teachers/T_pool5.npy" --set EVAL_CAND=32768 --set SAVE_EPOCHS=True --set "INIT_W=$R/PT_Aw256/model.pt" --set PREFETCH=12 --set PREP_THREADS=6 --set EMB_RAM=True --set SEED=11 --set INFER=False
# 45 мин  val 0.40125
ready A_lag12c_cdTpeg_w256L2_s11_e4 || job $L/A_lag12c_cdTpeg_w256L2_s11_e4.log $PY trank/train.py --name A_lag12c_cdTpeg_w256L2_s11_e4 --set DATASET=A --set PREDICT_TEST=True --set PACK_TAG=lag12c --set "DENSE=['num', 'sim', 'heur', 'pack', 'h2_d', 'h2_a', 'h2_w', 'h2_s', 'h2_c', 'h2_n', 'h2_r', 'h2_k', 'h2_f', 'h2_ug', 'h2_t', 'h2_ix', 'h3_ec', 'h3_lg12', 'h3_en']" --set WIDTH=256 --set HEADS=8 --set GN=8 --set GN_LEAN=True --set EPOCHS=2 --set WARMUP=0 --set COOL=1.0 --set "TEACHER=$R/teachers/T_pool5.npy" --set EVAL_CAND=32768 --set "INIT=$R/A_lag12c_plTpeg_w256L2_s11/ckpt_e4.pt" --set PREFETCH=12 --set PREP_THREADS=6 --set EMB_RAM=True --set SEED=11
# 90 мин  val 0.39893
p_A_lag12c_plTpeg_w256L2_s15 && job $L/A_lag12c_plTpeg_w256L2_s15.log $PY trank/train.py --name A_lag12c_plTpeg_w256L2_s15 --set DATASET=A --set PACK_TAG=lag12c --set "DENSE=['num', 'sim', 'heur', 'pack', 'h2_d', 'h2_a', 'h2_w', 'h2_s', 'h2_c', 'h2_n', 'h2_r', 'h2_k', 'h2_f', 'h2_ug', 'h2_t', 'h2_ix', 'h3_ec', 'h3_lg12', 'h3_en']" --set WIDTH=256 --set HEADS=8 --set GN=8 --set GN_LEAN=True --set EPOCHS=4 --set COOL=0 --set "TEACHER=$R/teachers/T_pool5.npy" --set EVAL_CAND=32768 --set SAVE_EPOCHS=True --set "INIT_W=$R/PT_Aw256/model.pt" --set PREFETCH=12 --set PREP_THREADS=6 --set EMB_RAM=True --set SEED=15 --set INFER=False
# 45 мин  val 0.40274
ready A_lag12c_cdTpeg_w256L2_s15_e4 || job $L/A_lag12c_cdTpeg_w256L2_s15_e4.log $PY trank/train.py --name A_lag12c_cdTpeg_w256L2_s15_e4 --set DATASET=A --set PREDICT_TEST=True --set PACK_TAG=lag12c --set "DENSE=['num', 'sim', 'heur', 'pack', 'h2_d', 'h2_a', 'h2_w', 'h2_s', 'h2_c', 'h2_n', 'h2_r', 'h2_k', 'h2_f', 'h2_ug', 'h2_t', 'h2_ix', 'h3_ec', 'h3_lg12', 'h3_en']" --set WIDTH=256 --set HEADS=8 --set GN=8 --set GN_LEAN=True --set EPOCHS=2 --set WARMUP=0 --set COOL=1.0 --set "TEACHER=$R/teachers/T_pool5.npy" --set EVAL_CAND=32768 --set "INIT=$R/A_lag12c_plTpeg_w256L2_s15/ckpt_e4.pt" --set PREFETCH=12 --set PREP_THREADS=6 --set EMB_RAM=True --set SEED=15
# 89 мин  val 0.39954
p_A_lag12c_plTpeg_w256L2_s16 && job $L/A_lag12c_plTpeg_w256L2_s16.log $PY trank/train.py --name A_lag12c_plTpeg_w256L2_s16 --set DATASET=A --set PACK_TAG=lag12c --set "DENSE=['num', 'sim', 'heur', 'pack', 'h2_d', 'h2_a', 'h2_w', 'h2_s', 'h2_c', 'h2_n', 'h2_r', 'h2_k', 'h2_f', 'h2_ug', 'h2_t', 'h2_ix', 'h3_ec', 'h3_lg12', 'h3_en']" --set WIDTH=256 --set HEADS=8 --set GN=8 --set GN_LEAN=True --set EPOCHS=4 --set COOL=0 --set "TEACHER=$R/teachers/T_pool5.npy" --set EVAL_CAND=32768 --set SAVE_EPOCHS=True --set "INIT_W=$R/PT_Aw256/model.pt" --set PREFETCH=12 --set PREP_THREADS=6 --set EMB_RAM=True --set SEED=16 --set INFER=False
# 45 мин  val 0.40244
ready A_lag12c_cdTpeg_w256L2_s16_e4 || job $L/A_lag12c_cdTpeg_w256L2_s16_e4.log $PY trank/train.py --name A_lag12c_cdTpeg_w256L2_s16_e4 --set DATASET=A --set PREDICT_TEST=True --set PACK_TAG=lag12c --set "DENSE=['num', 'sim', 'heur', 'pack', 'h2_d', 'h2_a', 'h2_w', 'h2_s', 'h2_c', 'h2_n', 'h2_r', 'h2_k', 'h2_f', 'h2_ug', 'h2_t', 'h2_ix', 'h3_ec', 'h3_lg12', 'h3_en']" --set WIDTH=256 --set HEADS=8 --set GN=8 --set GN_LEAN=True --set EPOCHS=2 --set WARMUP=0 --set COOL=1.0 --set "TEACHER=$R/teachers/T_pool5.npy" --set EVAL_CAND=32768 --set "INIT=$R/A_lag12c_plTpeg_w256L2_s16/ckpt_e4.pt" --set PREFETCH=12 --set PREP_THREADS=6 --set EMB_RAM=True --set SEED=16
# 90 мин  val 0.39953
p_A_lag12c_plTpeg_w256L2_s17 && job $L/A_lag12c_plTpeg_w256L2_s17.log $PY trank/train.py --name A_lag12c_plTpeg_w256L2_s17 --set DATASET=A --set PACK_TAG=lag12c --set "DENSE=['num', 'sim', 'heur', 'pack', 'h2_d', 'h2_a', 'h2_w', 'h2_s', 'h2_c', 'h2_n', 'h2_r', 'h2_k', 'h2_f', 'h2_ug', 'h2_t', 'h2_ix', 'h3_ec', 'h3_lg12', 'h3_en']" --set WIDTH=256 --set HEADS=8 --set GN=8 --set GN_LEAN=True --set EPOCHS=4 --set COOL=0 --set "TEACHER=$R/teachers/T_pool5.npy" --set EVAL_CAND=32768 --set SAVE_EPOCHS=True --set "INIT_W=$R/PT_Aw256/model.pt" --set PREFETCH=12 --set PREP_THREADS=6 --set EMB_RAM=True --set SEED=17 --set INFER=False
# 46 мин  val 0.40246
ready A_lag12c_cdTpeg_w256L2_s17_e4 || job $L/A_lag12c_cdTpeg_w256L2_s17_e4.log $PY trank/train.py --name A_lag12c_cdTpeg_w256L2_s17_e4 --set DATASET=A --set PREDICT_TEST=True --set PACK_TAG=lag12c --set "DENSE=['num', 'sim', 'heur', 'pack', 'h2_d', 'h2_a', 'h2_w', 'h2_s', 'h2_c', 'h2_n', 'h2_r', 'h2_k', 'h2_f', 'h2_ug', 'h2_t', 'h2_ix', 'h3_ec', 'h3_lg12', 'h3_en']" --set WIDTH=256 --set HEADS=8 --set GN=8 --set GN_LEAN=True --set EPOCHS=2 --set WARMUP=0 --set COOL=1.0 --set "TEACHER=$R/teachers/T_pool5.npy" --set EVAL_CAND=32768 --set "INIT=$R/A_lag12c_plTpeg_w256L2_s17/ckpt_e4.pt" --set PREFETCH=12 --set PREP_THREADS=6 --set EMB_RAM=True --set SEED=17
# 54 мин  val 0.38949
t_A_lag12c_f0of2_w256en_s21 && job $L/A_lag12c_f0of2_w256en_s21.log $PY trank/train.py --name A_lag12c_f0of2_w256en_s21 --set DATASET=A --set "FOLD=[0, 2]" --set PACK_TAG=lag12c --set "DENSE=['num', 'sim', 'heur', 'pack', 'h2_d', 'h2_a', 'h2_w', 'h2_s', 'h2_c', 'h2_n', 'h2_r', 'h2_k', 'h2_f', 'h2_ug', 'h2_t', 'h2_ix', 'h3_ec', 'h3_lg12', 'h3_en']" --set WIDTH=256 --set HEADS=8 --set EPOCHS=6 --set COOL=0.3334 --set EVAL_CAND=32768 --set PREFETCH=12 --set PREP_THREADS=6 --set EMB_RAM=True --set SEED=21 --set INFER=False
# 59 мин  val 0.38974
t_A_lag12c_f1of2_w256en_s21 && job $L/A_lag12c_f1of2_w256en_s21.log $PY trank/train.py --name A_lag12c_f1of2_w256en_s21 --set DATASET=A --set "FOLD=[1, 2]" --set PACK_TAG=lag12c --set "DENSE=['num', 'sim', 'heur', 'pack', 'h2_d', 'h2_a', 'h2_w', 'h2_s', 'h2_c', 'h2_n', 'h2_r', 'h2_k', 'h2_f', 'h2_ug', 'h2_t', 'h2_ix', 'h3_ec', 'h3_lg12', 'h3_en']" --set WIDTH=256 --set HEADS=8 --set EPOCHS=6 --set COOL=0.3334 --set EVAL_CAND=32768 --set PREFETCH=12 --set PREP_THREADS=6 --set EMB_RAM=True --set SEED=21 --set INFER=False
# 53 мин  val 0.39011
t_A_lag12c_f0of2_w256en_s22 && job $L/A_lag12c_f0of2_w256en_s22.log $PY trank/train.py --name A_lag12c_f0of2_w256en_s22 --set DATASET=A --set "FOLD=[0, 2]" --set PACK_TAG=lag12c --set "DENSE=['num', 'sim', 'heur', 'pack', 'h2_d', 'h2_a', 'h2_w', 'h2_s', 'h2_c', 'h2_n', 'h2_r', 'h2_k', 'h2_f', 'h2_ug', 'h2_t', 'h2_ix', 'h3_ec', 'h3_lg12', 'h3_en']" --set WIDTH=256 --set HEADS=8 --set EPOCHS=6 --set COOL=0.3334 --set EVAL_CAND=32768 --set PREFETCH=12 --set PREP_THREADS=6 --set EMB_RAM=True --set SEED=22 --set INFER=False
# 58 мин  val 0.38918
t_A_lag12c_f1of2_w256en_s22 && job $L/A_lag12c_f1of2_w256en_s22.log $PY trank/train.py --name A_lag12c_f1of2_w256en_s22 --set DATASET=A --set "FOLD=[1, 2]" --set PACK_TAG=lag12c --set "DENSE=['num', 'sim', 'heur', 'pack', 'h2_d', 'h2_a', 'h2_w', 'h2_s', 'h2_c', 'h2_n', 'h2_r', 'h2_k', 'h2_f', 'h2_ug', 'h2_t', 'h2_ix', 'h3_ec', 'h3_lg12', 'h3_en']" --set WIDTH=256 --set HEADS=8 --set EPOCHS=6 --set COOL=0.3334 --set EVAL_CAND=32768 --set PREFETCH=12 --set PREP_THREADS=6 --set EMB_RAM=True --set SEED=22 --set INFER=False
need_T_oofW && job $L/T_oofW.log $PY trank/teacher.py T_oofW A_lag12c_f0of2_w256en_s21 A_lag12c_f1of2_w256en_s21 A_lag12c_f0of2_w256en_s22 A_lag12c_f1of2_w256en_s22 EVAL_CAND=16384
# 28 мин  val 0.27516
ready A_lag12c_cdRWgl_s1_e4 || job $L/A_lag12c_cdRWgl_s1_e4.log $PY trank/train.py --name A_lag12c_cdRWgl_s1_e4 --set DATASET=A --set PREDICT_TEST=True --set PACK_TAG=lag12c --set "DENSE=['num', 'sim', 'heur', 'pack', 'h2_d', 'h2_a', 'h2_w', 'h2_s', 'h2_c', 'h2_n', 'h2_r', 'h2_k', 'h2_f', 'h2_ug', 'h2_t', 'h2_ix', 'h3_ec', 'h3_lg12']" --set GN=8 --set GN_LEAN=True --set EPOCHS=2 --set WARMUP=0 --set COOL=1.0 --set "RES_T=$R/teachers/T_oofW.npy" --set EVAL_CAND=32768 --set "INIT=$R/A_lag12c_plgl_s1/ckpt_e4.pt" --set PREFETCH=12 --set PREP_THREADS=6 --set EMB_RAM=True --set SEED=1
# 28 мин  val 0.27978
ready A_lag12c_cdRWgl_s2_e4 || job $L/A_lag12c_cdRWgl_s2_e4.log $PY trank/train.py --name A_lag12c_cdRWgl_s2_e4 --set DATASET=A --set PREDICT_TEST=True --set PACK_TAG=lag12c --set "DENSE=['num', 'sim', 'heur', 'pack', 'h2_d', 'h2_a', 'h2_w', 'h2_s', 'h2_c', 'h2_n', 'h2_r', 'h2_k', 'h2_f', 'h2_ug', 'h2_t', 'h2_ix', 'h3_ec', 'h3_lg12']" --set GN=8 --set GN_LEAN=True --set EPOCHS=2 --set WARMUP=0 --set COOL=1.0 --set "RES_T=$R/teachers/T_oofW.npy" --set EVAL_CAND=32768 --set "INIT=$R/A_lag12c_plgl_s2/ckpt_e4.pt" --set PREFETCH=12 --set PREP_THREADS=6 --set EMB_RAM=True --set SEED=2
# 110 мин  val 0.39383
p_A_lag12c_plgl_s4 && job $L/A_lag12c_plgl_s4.log $PY trank/train.py --name A_lag12c_plgl_s4 --set DATASET=A --set PACK_TAG=lag12c --set "DENSE=['num', 'sim', 'heur', 'pack', 'h2_d', 'h2_a', 'h2_w', 'h2_s', 'h2_c', 'h2_n', 'h2_r', 'h2_k', 'h2_f', 'h2_ug', 'h2_t', 'h2_ix', 'h3_ec', 'h3_lg12']" --set GN=8 --set GN_LEAN=True --set EPOCHS=4 --set COOL=0 --set EVAL_CAND=32768 --set SAVE_EPOCHS=True --set PREFETCH=12 --set PREP_THREADS=6 --set EMB_RAM=True --set SEED=4 --set INFER=False
# 29 мин  val 0.28403
ready A_lag12c_cdRWgl_s4_e4 || job $L/A_lag12c_cdRWgl_s4_e4.log $PY trank/train.py --name A_lag12c_cdRWgl_s4_e4 --set DATASET=A --set PREDICT_TEST=True --set PACK_TAG=lag12c --set "DENSE=['num', 'sim', 'heur', 'pack', 'h2_d', 'h2_a', 'h2_w', 'h2_s', 'h2_c', 'h2_n', 'h2_r', 'h2_k', 'h2_f', 'h2_ug', 'h2_t', 'h2_ix', 'h3_ec', 'h3_lg12']" --set GN=8 --set GN_LEAN=True --set EPOCHS=2 --set WARMUP=0 --set COOL=1.0 --set "RES_T=$R/teachers/T_oofW.npy" --set EVAL_CAND=32768 --set "INIT=$R/A_lag12c_plgl_s4/ckpt_e4.pt" --set PREFETCH=12 --set PREP_THREADS=6 --set EMB_RAM=True --set SEED=4
# 104 мин  val 0.39493
p_A_lag12c_plgl_s5 && job $L/A_lag12c_plgl_s5.log $PY trank/train.py --name A_lag12c_plgl_s5 --set DATASET=A --set PACK_TAG=lag12c --set "DENSE=['num', 'sim', 'heur', 'pack', 'h2_d', 'h2_a', 'h2_w', 'h2_s', 'h2_c', 'h2_n', 'h2_r', 'h2_k', 'h2_f', 'h2_ug', 'h2_t', 'h2_ix', 'h3_ec', 'h3_lg12']" --set GN=8 --set GN_LEAN=True --set EPOCHS=4 --set COOL=0 --set EVAL_CAND=32768 --set SAVE_EPOCHS=True --set PREFETCH=12 --set PREP_THREADS=6 --set EMB_RAM=True --set SEED=5 --set INFER=False
# 28 мин  val 0.27915
ready A_lag12c_cdRWgl_s5_e4 || job $L/A_lag12c_cdRWgl_s5_e4.log $PY trank/train.py --name A_lag12c_cdRWgl_s5_e4 --set DATASET=A --set PREDICT_TEST=True --set PACK_TAG=lag12c --set "DENSE=['num', 'sim', 'heur', 'pack', 'h2_d', 'h2_a', 'h2_w', 'h2_s', 'h2_c', 'h2_n', 'h2_r', 'h2_k', 'h2_f', 'h2_ug', 'h2_t', 'h2_ix', 'h3_ec', 'h3_lg12']" --set GN=8 --set GN_LEAN=True --set EPOCHS=2 --set WARMUP=0 --set COOL=1.0 --set "RES_T=$R/teachers/T_oofW.npy" --set EVAL_CAND=32768 --set "INIT=$R/A_lag12c_plgl_s5/ckpt_e4.pt" --set PREFETCH=12 --set PREP_THREADS=6 --set EMB_RAM=True --set SEED=5
# 110 мин  val 0.39476
p_A_lag12c_plgl_s6 && job $L/A_lag12c_plgl_s6.log $PY trank/train.py --name A_lag12c_plgl_s6 --set DATASET=A --set PACK_TAG=lag12c --set "DENSE=['num', 'sim', 'heur', 'pack', 'h2_d', 'h2_a', 'h2_w', 'h2_s', 'h2_c', 'h2_n', 'h2_r', 'h2_k', 'h2_f', 'h2_ug', 'h2_t', 'h2_ix', 'h3_ec', 'h3_lg12']" --set GN=8 --set GN_LEAN=True --set EPOCHS=4 --set COOL=0 --set EVAL_CAND=32768 --set SAVE_EPOCHS=True --set PREFETCH=12 --set PREP_THREADS=6 --set EMB_RAM=True --set SEED=6 --set INFER=False
# 29 мин  val 0.27643
ready A_lag12c_cdRWgl_s6_e4 || job $L/A_lag12c_cdRWgl_s6_e4.log $PY trank/train.py --name A_lag12c_cdRWgl_s6_e4 --set DATASET=A --set PREDICT_TEST=True --set PACK_TAG=lag12c --set "DENSE=['num', 'sim', 'heur', 'pack', 'h2_d', 'h2_a', 'h2_w', 'h2_s', 'h2_c', 'h2_n', 'h2_r', 'h2_k', 'h2_f', 'h2_ug', 'h2_t', 'h2_ix', 'h3_ec', 'h3_lg12']" --set GN=8 --set GN_LEAN=True --set EPOCHS=2 --set WARMUP=0 --set COOL=1.0 --set "RES_T=$R/teachers/T_oofW.npy" --set EVAL_CAND=32768 --set "INIT=$R/A_lag12c_plgl_s6/ckpt_e4.pt" --set PREFETCH=12 --set PREP_THREADS=6 --set EMB_RAM=True --set SEED=6
# 55 мин  val 0.39428
p_A_lag12c_plgl_s7 && job $L/A_lag12c_plgl_s7.log $PY trank/train.py --name A_lag12c_plgl_s7 --set DATASET=A --set PACK_TAG=lag12c --set "DENSE=['num', 'sim', 'heur', 'pack', 'h2_d', 'h2_a', 'h2_w', 'h2_s', 'h2_c', 'h2_n', 'h2_r', 'h2_k', 'h2_f', 'h2_ug', 'h2_t', 'h2_ix', 'h3_ec', 'h3_lg12']" --set GN=8 --set GN_LEAN=True --set EPOCHS=4 --set COOL=0 --set EVAL_CAND=32768 --set SAVE_EPOCHS=True --set PREFETCH=12 --set PREP_THREADS=6 --set EMB_RAM=True --set SEED=7 --set INFER=False
# 28 мин  val 0.27998
ready A_lag12c_cdRWgl_s7_e4 || job $L/A_lag12c_cdRWgl_s7_e4.log $PY trank/train.py --name A_lag12c_cdRWgl_s7_e4 --set DATASET=A --set PREDICT_TEST=True --set PACK_TAG=lag12c --set "DENSE=['num', 'sim', 'heur', 'pack', 'h2_d', 'h2_a', 'h2_w', 'h2_s', 'h2_c', 'h2_n', 'h2_r', 'h2_k', 'h2_f', 'h2_ug', 'h2_t', 'h2_ix', 'h3_ec', 'h3_lg12']" --set GN=8 --set GN_LEAN=True --set EPOCHS=2 --set WARMUP=0 --set COOL=1.0 --set "RES_T=$R/teachers/T_oofW.npy" --set EVAL_CAND=32768 --set "INIT=$R/A_lag12c_plgl_s7/ckpt_e4.pt" --set PREFETCH=12 --set PREP_THREADS=6 --set EMB_RAM=True --set SEED=7
# 55 мин  val 0.39648
p_A_lag12c_plgl_s8 && job $L/A_lag12c_plgl_s8.log $PY trank/train.py --name A_lag12c_plgl_s8 --set DATASET=A --set PACK_TAG=lag12c --set "DENSE=['num', 'sim', 'heur', 'pack', 'h2_d', 'h2_a', 'h2_w', 'h2_s', 'h2_c', 'h2_n', 'h2_r', 'h2_k', 'h2_f', 'h2_ug', 'h2_t', 'h2_ix', 'h3_ec', 'h3_lg12']" --set GN=8 --set GN_LEAN=True --set EPOCHS=4 --set COOL=0 --set EVAL_CAND=32768 --set SAVE_EPOCHS=True --set PREFETCH=12 --set PREP_THREADS=6 --set EMB_RAM=True --set SEED=8 --set INFER=False
# 28 мин  val 0.28247
ready A_lag12c_cdRWgl_s8_e4 || job $L/A_lag12c_cdRWgl_s8_e4.log $PY trank/train.py --name A_lag12c_cdRWgl_s8_e4 --set DATASET=A --set PREDICT_TEST=True --set PACK_TAG=lag12c --set "DENSE=['num', 'sim', 'heur', 'pack', 'h2_d', 'h2_a', 'h2_w', 'h2_s', 'h2_c', 'h2_n', 'h2_r', 'h2_k', 'h2_f', 'h2_ug', 'h2_t', 'h2_ix', 'h3_ec', 'h3_lg12']" --set GN=8 --set GN_LEAN=True --set EPOCHS=2 --set WARMUP=0 --set COOL=1.0 --set "RES_T=$R/teachers/T_oofW.npy" --set EVAL_CAND=32768 --set "INIT=$R/A_lag12c_plgl_s8/ckpt_e4.pt" --set PREFETCH=12 --set PREP_THREADS=6 --set EMB_RAM=True --set SEED=8
# 54 мин  val 0.39668
p_A_lag12c_plgl_s9 && job $L/A_lag12c_plgl_s9.log $PY trank/train.py --name A_lag12c_plgl_s9 --set DATASET=A --set PACK_TAG=lag12c --set "DENSE=['num', 'sim', 'heur', 'pack', 'h2_d', 'h2_a', 'h2_w', 'h2_s', 'h2_c', 'h2_n', 'h2_r', 'h2_k', 'h2_f', 'h2_ug', 'h2_t', 'h2_ix', 'h3_ec', 'h3_lg12']" --set GN=8 --set GN_LEAN=True --set EPOCHS=4 --set COOL=0 --set EVAL_CAND=32768 --set SAVE_EPOCHS=True --set PREFETCH=12 --set PREP_THREADS=6 --set EMB_RAM=True --set SEED=9 --set INFER=False
# 28 мин  val 0.27388
ready A_lag12c_cdRWgl_s9_e4 || job $L/A_lag12c_cdRWgl_s9_e4.log $PY trank/train.py --name A_lag12c_cdRWgl_s9_e4 --set DATASET=A --set PREDICT_TEST=True --set PACK_TAG=lag12c --set "DENSE=['num', 'sim', 'heur', 'pack', 'h2_d', 'h2_a', 'h2_w', 'h2_s', 'h2_c', 'h2_n', 'h2_r', 'h2_k', 'h2_f', 'h2_ug', 'h2_t', 'h2_ix', 'h3_ec', 'h3_lg12']" --set GN=8 --set GN_LEAN=True --set EPOCHS=2 --set WARMUP=0 --set COOL=1.0 --set "RES_T=$R/teachers/T_oofW.npy" --set EVAL_CAND=32768 --set "INIT=$R/A_lag12c_plgl_s9/ckpt_e4.pt" --set PREFETCH=12 --set PREP_THREADS=6 --set EMB_RAM=True --set SEED=9
true
