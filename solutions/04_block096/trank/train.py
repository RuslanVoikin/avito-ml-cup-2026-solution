#! /usr/bin/env python3
"""Обучение ранкера trank (trank/model.py) на кэшах стенда: данные M / A -> плотные признаки -> модель -> val, holdout, tval.

Запуск из корня репозитория; настройки — переменные ниже, любую можно переопределить с командной строки:

    python trank/train.py [--name ИМЯ] [--set KEY=VALUE ...]

Результат: runs/trank/<ИМЯ>/ — val_pred.parquet (test_pred, tval_pred, holdout_pred), result.json, model.pt;
строка прогона — trank/results.tsv.
"""
import ast
import csv
import fcntl
import json
import math
import os
import queue
import sys
import threading
import time
from pathlib import Path

# =============================================================================
# КОНФИГУРАЦИЯ
# =============================================================================

# ---- 1. Данные ---------------------------------------------------------------
DATASET = "M"               # "M" — мини-стенд (723 тыс. лент), "A" — весь train (3.15 млн лент)
TRAIN_FEEDS_LIMIT = 0       # >0: случайные N лент train (проверка конфигурации); 0 — все
HOLDOUT_H250 = (2, 3, 4)    # ленты train с такими h250 не обучают: отложенная выборка (~1.2%)
TVAL_DAYS = ()              # тест-подобная валидация: дни сентября, напр. (17, 18, 19) — обучение на более ранних днях,
                            # найденные случайные ленты этих дней (post > TVAL_POST) откладываются с метками
TVAL_POST = 0.5
FOLD = ()                   # (k, K): ленты пользователей части k из K (D.train_fold, хэш user_id) в обучение не идут —
                            # на них прогон честный; из таких прогонов teacher.py собирает учителя «вне выборки»
PREDICT_TEST = False        # посчитать скоры test (test_pred.parquet)
PACK_TAG = ""               # "lag12" / "lag6": pack с популярностью «с отставанием» (nextrec_bench/build_pack_lag.py); в DENSE добавить h3_lg12 / h3_lg6
TRAIN_BACK = False          # учить только на лентах train, у которых таблицы «с отставанием» смотрят назад (lg_fwd = 0), как у val и test
VIEW_MAX = 0                # >0: ленты train, у которых в истории больше стольких событий типа 1 (просмотр), не обучают. В val / test потолок
                            # просмотров ~100 (больше 120 — у 0.4% лент), в train у 26% лент он ~200; проверка, вредит ли второй режим
DROP_RANDOM = 0.0           # контроль к VIEW_MAX: не обучать случайную долю лент train

# ---- 2. Плотные признаки кандидата -------------------------------------------
# группы nextrec_bench/data.py: num, sim, heur, pack, h2_* (12 групп heur2), h3_* (data/cache/H3F)
H2 = ["h2_d", "h2_a", "h2_w", "h2_s", "h2_c", "h2_n", "h2_r", "h2_k", "h2_f", "h2_ug", "h2_t", "h2_ix"]
DENSE = ["num", "sim", "heur", "pack"] + H2 + ["h3_ec"]
SCALER_FEEDS = 20000        # лент train для среднего и std каждого столбца
X_CLAMP = 6.0               # обрезка нормированных признаков

# ---- 3. Модель --------------------------------------------------------------
WIDTH = 128                 # ширина токена: 128 или 192
HEADS = 4
LAYERS = 2                  # пар «внимание к истории + внимание по кандидатам»
DROPOUT = 0.1
HIST_DROP = 0.0             # обучение: каждое событие истории выбрасывается с этой вероятностью (маска in_h); плотные признаки не меняются
X_DROP = 0.0                # обучение: каждый нормированный плотный признак кандидата обнуляется с этой вероятностью
TOPK = 16                   # сколько ближайших событий истории берёт выборка
RETRIEVAL = True            # выключатели частей модели (для абляций)
CAND_ATTN = True
COS_BIAS = True
GATES = True
AUX_HEAD = True
DOMAIN = False              # вектор типа ленты (прод / случайная); в описании идеи не раскрыт, по умолчанию выключен
DOM_LIN = False             # линейная поправка скора по плотным признакам только для случайных лент (val и test — случайные)
IV = 0                      # >0: поведенческие векторы объявлений (data/cache/IV, trank/build_iv.py) этой размерности — в токены кандидата и
                            # событий истории, их косинус — в логиты внимания кандидата к истории
IV_KIND = "ivf"             # "iv" — только обученная таблица; "ivf" — плюс свёрнутые векторы редких объявлений
IDE = 0                     # № 1050: >0 — обучаемая таблица ID объявлений этой размерности (словарь и номера — trank/build_ids.py,
                            # data/cache/ID): вектор ID идёт в токены событий истории и, при ID_SIDE="hc", кандидата
ID_MIN = 10                 # порог словаря: событий истории train (кэш BM) у объявления
ID_SIDE = "h"               # "h" — только события истории; "hc" — ещё и кандидат (та же таблица)
ID_CDET = True              # вектор ID кандидата читается без градиента в таблицу: таблицу учат только события истории,
                            # метку своей строки через ID кандидата не заучить
ID_XFIT = False             # две таблицы крест-накрест по пользователям (D.train_fold, 2 части): лента train читает таблицу чужой части
                            # (без градиента в неё), а её градиент пишется в таблицу своей части — следов меток своего пользователя в
                            # прочитанном векторе нет. Оценка (val / test / tval / holdout) читает среднее двух таблиц
ID_DROP = 0.1               # обучение: доля номеров ID, заменяемых на «неизвестный»
GN = 0                      # № 378: >0 — графовый блок: до стольких «держателей» кандидата (другие пользователи train с этим объявлением в
                            # истории; выборка соседей «с отставанием» — trank/build_gn.py, data/cache/GN) читает токен кандидата
GN_LEAN = False             # True: без давности ленты держателя и числа рёбер объявления (у train граф мельче, чем у val / test)
GN_POOL = 0                 # >0: вторая часть графа — до стольких держателей из пула лент того же периода (val / test: истории val ∪ test;
                            # train: случайные ленты train той же плотности; build_gn.py pool); окно [d−3, d+4] дней, в том числе позже моей ленты
GN_ADJ = 0                  # >0: второй шаг по графу — столько соседних событий истории держателя с каждой стороны от объявления
CC_BIAS = False             # косинус между кандидатами — добавка к логитам их самовнимания (свой вес у головы, с нуля)
HIST_LAYERS = 1             # блоков самовнимания по [пользователь, история]
FF_MULT = 2                 # ширина внутреннего слоя FFN блоков внимания: FF_MULT·WIDTH
NUM_EMB = 0                 # >0: периодические эмбеддинги плотных признаков (PLR), столько чисел на признак, вместе с сырыми в MLP
X_LAYERS = 2                # слоёв MLP плотных признаков
RETR_SIG = False            # выборка из истории без softmax: веса sigmoid(логит − порог), сумма по 16 событиям не нормируется
CAND_DROP = 0.0             # обучение: каждый НЕ кликнутый кандидат ленты выбрасывается с этой вероятностью (маска in_m)
F_ENC = 0                   # >0: поля f1–f5 дополнительно подаются кусочно-линейным кодом из стольких отрезков на [0, 1] и флагами
                            # «на минимуме» / «на максимуме» (поля — квантили с сеткой 1/56 … 1/64; минимум — «статистики нет»)
X_REL = False               # к плотным признакам добавить их z-оценку внутри ленты (x − среднее ленты) / std ленты

# ---- 4. Обучение ------------------------------------------------------------
EPOCHS = 3
MAX_FEEDS = 512             # лент в батче не больше
MAX_CAND = 32768            # кандидатов в батче с учётом добивки не больше (ленты сгруппированы по длине, шаг 16)
OPT = "muon"                # "muon": Muon на матрицах линейных слоёв + AdamW на остальном; "adamw": всё AdamW
MU_MOM = 0.95               # momentum Muon (Нестеров)
ACT = "gelu"                # активация в модели: "gelu" / "silu" / "relu" (model.ACT)
NORM = "ln"                 # нормализация в модели: "ln" — LayerNorm, "rms" — RMSNorm (model.NORM)
LR = 2e-3
WARMUP = 500
COOL = 0.2                  # доля шагов в конце: остывание шага, батчи из случайных лент
LR_FLOOR = 0.03
WD = 0.02
CLIP = 1.0
AUX_W = (0.5, 0.1)          # вес вспомогательного лосса (порядок прода): до остывания и в его конце
AUX_TAU = 10.0              # цель вспомогательной головы — softmax(−pos / AUX_TAU)
LOSS = "ce"                 # "ce" — softmax по ленте; "lambda" — пары (клик, не клик) с весом |ΔNDCG| (LambdaRank); "cebce" — ce + BCE_W·BCE
BCE_W = 0.5                 # вес поточечной BCE (сумма по кандидатам ленты) в LOSS="cebce"
LAM_MU = 0.0                # LOSS="lambda": добавка к весу пары (чтобы пары в хвосте ленты не теряли градиент)
CE_W = 0.0                  # LOSS="lambda": вес softmax-CE в смеси
PSEUDO_W = 0.0              # >0: вспомогательный лосс на псевдо-лентах из истории того же батча (trank/pseudo.py): позитив — прошлый клик
                            # в ленте (событие истории с источником 1 и типом 1 среди PSEUDO_K самых свежих), контекст — события старше,
PSEUDO_K = 8                # негативы — PSEUDO_NEG некликнутых кандидатов своей ленты; X и user_embedding у псевдо-лент нулевые
PSEUDO_NEG = 63
PSEUDO_X = False            # True: у псевдо-лент считаются на лету признаки близости к (урезанной) истории — группы sim, heur, h2_*;
                            # остальные группы (num, pack, h3_*) у них нулевые после нормировки. False: весь X нулевой
PSEUDO_SPLITS = ()          # ("val",) / ("val", "test"): батч шага с вероятностью PSEUDO_SHARE берётся из лент этих сплитов и учит ТОЛЬКО
PSEUDO_SHARE = 0.05         # псевдо-лосс (метки не читаются: негативы — все кандидаты ленты). Адаптация к периоду и составу test
PSEUDO_COOL = True          # False: в остывании (последние COOL шагов) вес псевдо-лосса падает до нуля вместе с шагом
LEN_W = 0.0                 # вес ленты в основном лоссе: (log2(1 + длина) / log2(65)) ** (−LEN_W); > 0 — короткие ленты весят больше
                            # (в NDCG по всей ленте перестановка в короткой ленте стоит дороже)
FOCAL = 0.0                 # ≠0: вес ленты в основном лоссе (1 − p) ** FOCAL, где p — доля softmax модели на кликнутых кандидатах
                            # (без градиента); веса нормированы к среднему 1 по батчу. > 0 — упор на ленты, где модель ошибается
RDROP = 0.0                 # >0: R-Drop — второй проход батча с другими масками dropout / HIST_DROP; основной лосс — среднее CE двух
                            # проходов + RDROP · симметричная KL между их softmax по ленте
EMA = 0.0                   # >0: скользящее среднее весов с этим затуханием; итоговые скоры — от усреднённых весов
TEACHER = ""                # дистилляция: файл trank/teacher.py — средний логит учителей по строкам кэша train (центрирован в ленте)
TEACHER_W = 0.5             # цель ленты = (1 − TEACHER_W)·y / sum(y) + TEACHER_W·softmax(учитель)
VAL_FIT = ()                # дни val (22, 24), ленты которых подмешиваются в обучение: батч шага с вероятностью VAL_SHARE — из них
VAL_SHARE = 0.005           # (цель — только клики, вспомогательного лосса нет); честная оценка — по другому дню val
KD_SPLITS = ()              # ("test",) / ("val", "test"): ленты этих сплитов БЕЗ меток подмешиваются в обучение — батч шага с вероятностью
KD_RUNS = ()                # KD_SHARE из них, цель ленты — softmax среднего скора прогонов KD_RUNS (каталоги runs/trank, их val_pred /
KD_SHARE = 0.02             # test_pred.parquet). С "val" оценка val — на лентах, чьи входы (не метки) модель видела, как будет на test
NEG_BELOW_W = 1.0           # <1: вес некликнутых кандидатов НИЖЕ последнего клика в лентах прода (post < 0.5) в softmax основного лосса
                            # (лента обрезана у глубины просмотра: ниже последнего клика кандидаты, возможно, не увидены); 1 — выключено
MEMB_W = 0.0                # >0: вспомогательная голова «строка из ленты прода или из найденной случайной» (отбор прода) — BCE по строкам
                            # на токене кандидата ДО внимания (построчные входы), вес MEMB_W; у строк val / test головы нет
HOLD_W = 0.0                # >0: вспомогательная голова «объявление держит в истории другой пользователь val ∪ test» (столбец o_users
                            # группы pack > 0) на контентной части токена кандидата, BCE по строкам train с весом HOLD_W
NEXT_W = 0.0                # >0: вторая вспомогательная голова по более поздней истории того же пользователя (trank/build_next.py,
                            # data/cache/NE; есть у 18.5% лент train): softmax по ленте к кандидатам, с которыми позже было любое событие,
                            # и отдельно — к кандидатам с событием глубже просмотра (тип не 1); вес каждого лосса NEXT_W
PAST = 0                    # >0: прошлая лента того же пользователя (trank/build_past.py, data/cache/PF) — до стольких её показов
                            # (сначала кликнутые, затем по позиции показа) идут второй последовательностью в контекст кандидатов
ONLY_RANDOM = False         # учить только на найденных случайных лентах train (post > 0.5): дообучение готовой модели малым шагом,
                            # INIT=<model.pt> LR=2e-4 WARMUP=0 COOL=1.0 EPOCHS=2
RES_T = ""                  # ученик на остатке: .npy по строкам кэша train (как TEACHER, например T_oof2 — скоры пула вне выборки,
RES_A = 1.0                 # центрированы в ленте) прибавляется к логиту ученика с весом RES_A в softmax основного лосса и заморожен; скоры
                            # val / test — только сам ученик (то, чего пулу не хватает), в смесь он идёт отдельной группой. Учитель не нужен
FEED_W = None              # путь к .npy: вес каждой ленты кэша train в основном лоссе (trank/adv_weights.py — веса под состав test)
RANDOM_SHARE = 0.02         # в остывании: вероятность, что батч шага взят из найденных случайных лент (post > 0.5)
AMP = True                  # bf16 autocast (головы и softmax выборки — в fp32)
EVAL_CAND = 65536           # кандидатов в батче оценки
EVAL_EPOCHS = True          # после каждой эпохи считать val, holdout и tval (только для журнала; итог — последний шаг)
SAVE_EPOCHS = False         # после каждой эпохи сохранять ckpt_e<k>.pt (веса и состояние оптимизаторов) — для продолжения через INIT
INIT = ""                   # путь к ckpt_e<k>.pt: начать с этих весов и состояния оптимизаторов. Плато и остывание раздельно:
                            # плато — COOL=0, SAVE_EPOCHS=True; остывание — INIT=<чекпойнт>, COOL=1.0, WARMUP=0, EPOCHS=2
INIT_W = ""                 # путь к model.pt (например, trank/pretrain.py): только веса, совпадающие по имени и форме; оптимизаторы и
                            # нормировка — с нуля. В отличие от INIT, это старт обычного обучения с предобученных весов
INIT_SKIP = ()              # префиксы имён параметров, которые из INIT_W не брать (например, ("head", "lin", "aux", "c_x"))
INFER = "auto"              # "auto": в каталоге прогона уже есть model.pt — не обучать, а посчитать из него скоры val, holdout и test
                            # (INIT, INIT_W, TEACHER, RES_T нужны только обучению и не читаются); True — только из model.pt; False — обучать
LOG_EVERY = 200
PREFETCH = 8                # батчей готовится наперёд
PREP_THREADS = 3            # потоков подготовки батчей (чтение кэшей и признаки)
ADVISE = True               # просить ядро читать строки будущих батчей с диска заранее (см. advise)
EMB_RAM = False             # таблицу эмбеддингов train держать в памяти процесса (A: 10.4 ГБ), а не в mmap
SEED = 0
DEVICE = "cuda"
NAME = ""                   # пусто -> <DATASET>_w<WIDTH>_<время>
RESULTS_TSV = "results.tsv"

# =============================================================================

# INFER: эти настройки задают входы и архитектуру — у прогона из model.pt они обязаны совпасть с настройками обучения
INFER_SAME = ("DATASET", "PACK_TAG", "DENSE", "WIDTH", "HEADS", "LAYERS", "DROPOUT", "RETRIEVAL", "CAND_ATTN", "COS_BIAS", "GATES",
              "AUX_HEAD", "DOMAIN", "TOPK", "DOM_LIN", "CC_BIAS", "HIST_LAYERS", "NUM_EMB", "X_LAYERS", "RETR_SIG", "IV", "IV_KIND",
              "MEMB_W", "PAST", "HOLD_W", "NEXT_W", "IDE", "ID_MIN", "ID_SIDE", "ID_CDET", "ID_DROP", "ID_XFIT", "GN", "GN_ADJ",
              "GN_LEAN", "GN_POOL", "FF_MULT", "X_REL", "F_ENC", "X_CLAMP", "ACT", "NORM", "AMP", "HOLDOUT_H250", "TVAL_DAYS",
              "EVAL_CAND", "MAX_CAND", "LOSS")


def _cli():
    a = sys.argv[1:]
    i = 0
    while i < len(a):
        if a[i] == "--name":
            globals()["NAME"] = a[i + 1]
            i += 2
        elif a[i] == "--set":
            k, v = a[i + 1].split("=", 1)
            assert k in globals() and k.isupper(), f"нет настройки {k}"
            try:
                v = ast.literal_eval(v)
            except (ValueError, SyntaxError):
                pass
            globals()[k] = v
            i += 2
        else:
            raise SystemExit(f"неизвестный аргумент {a[i]}")


if __name__ == "__main__":
    _cli()

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "nextrec_bench"))
sys.path.insert(0, str(HERE.parent / "src"))
os.environ.setdefault("POLARS_MAX_THREADS", "8")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import data as D  # noqa: E402
from lab import auc_per_feed, ndcg_per_feed  # noqa: E402
from model import TRank, lr_at, split_params  # noqa: E402
import pseudo as PS  # noqa: E402

RUNS = D.DROOT / "runs" / "trank"
KEEP = ("C", "H", "u", "in_m", "in_h", "cm", "hm", "cat", "hev", "hsrc", "hcat", "y", "nm")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- батчи

def dense_inputs(b):
    """Плотные признаки кандидатов [B, M, x_dim] в порядке DENSE."""
    parts, h2 = [], None
    for g in DENSE:
        if g == "num":
            parts.append(D.num_feats(b))
        elif g == "sim":
            parts.append(D.sim_feats(b))
        elif g == "heur":
            parts.append(D.heur_feats(b))
        elif g == "pack":
            parts.append(D.pack_feats(b))
        elif g in D.H2_GROUPS:
            if h2 is None:
                h2 = b["h2"] if "h2" in b else D.H2.heur2_feats(b)
            parts.append(h2[..., D.H2_GROUPS[g]])
        elif g in D.H3_GROUPS:
            parts.append(b[g])
        else:
            raise KeyError(g)
    return torch.nan_to_num(torch.cat([p.float() for p in parts], -1), nan=0.0, posinf=0.0, neginf=0.0)


def pseudo_x(pb, scaler):
    """Нормированные плотные признаки псевдо-ленты: группы, зависящие только от эмбеддингов и истории (sim, heur, h2_*),
    считаются на лету по урезанной истории; остальные — нули (среднее train). f и user_embedding у псевдо-лент нулевые."""
    im = pb["in_m"]
    q = dict(pb)
    q["f"] = torch.zeros(*im.shape, D.NUM_F, device=im.device)
    q["nm"], q["nh"] = im.sum(1), pb["in_h"].sum(1)
    parts, have, h2 = [], [], None
    for g in DENSE:
        if g == "sim":
            v = D.sim_feats(q)
        elif g == "heur":
            v = D.heur_feats(q)
        elif g in D.H2_GROUPS:
            h2 = D.H2.heur2_feats(q) if h2 is None else h2
            v = h2[..., D.H2_GROUPS[g]]
        else:
            v = None
        parts.append(torch.zeros(*im.shape, D.DENSE_DIMS[g], device=im.device) if v is None else v.float())
        have.append(torch.full((D.DENSE_DIMS[g],), v is not None, device=im.device))
    X = torch.nan_to_num(torch.cat(parts, -1), nan=0.0, posinf=0.0, neginf=0.0)
    X = ((X - scaler[0]) / scaler[1]).clamp(-X_CLAMP, X_CLAMP) * torch.cat(have)
    return X * im[..., None]


def x_dim():
    return sum(D.DENSE_DIMS[g] for g in DENSE) * (2 if X_REL else 1) + (5 * (F_ENC + 2) if F_ENC else 0)


def lambda_loss(score, y, mask):
    """LambdaRank: сумма по парам (клик i, не клик j) веса |ΔNDCG_ij| + LAM_MU на log(1 + exp(−(s_i − s_j))); число на ленту."""
    s = score.float().masked_fill(~mask, -1e4)
    d = s[:, :, None] - s[:, None, :]                                    # [B, M, M]: s_i − s_j
    rank = 1.0 + (d < 0).float().sum(-1)                                 # место i (1 — верх); добивка всегда ниже
    disc = 1.0 / torch.log2(1.0 + rank)
    npos = y.sum(-1).clamp_min(1)
    k = torch.arange(1, y.shape[1] + 1, device=y.device).float()
    idcg = ((1.0 / torch.log2(1.0 + k))[None] * (k[None] <= npos[:, None])).sum(-1)
    w = ((disc[:, :, None] - disc[:, None, :]).abs() / idcg[:, None, None] + LAM_MU).detach()
    if LOSS == "bpr":           # все пары (клик, не клик) с равным весом; на ленту — среднее по её парам, умноженное на 4 (масштаб CE)
        w = 4.0 / (npos * (mask.sum(-1) - y.sum(-1)).clamp_min(1))[:, None, None]
    pair = (y[:, :, None] > 0.5) & (y[:, None, :] < 0.5) & mask[:, :, None] & mask[:, None, :]
    return (F.softplus(-d) * w * pair).sum((1, 2))


class Past:
    """Показы прошлой ленты того же пользователя (кэш A) для лент батча: до K показов — сначала кликнутые, затем по позиции."""

    def __init__(self, K):
        p = D.DATASETS["A"]
        L = lambda k: np.load(p / f"{k}.npy", mmap_mode="r")  # noqa: E731
        self.K = K
        self.mlen = np.asarray(L("mlen")).astype(np.int64)
        self.coff = np.r_[0, np.cumsum(self.mlen)]
        self.cidx, self.cat, self.target, self.pos, self.E = L("cidx"), L("cat"), L("target"), L("pos"), L("emb")
        self.src, self.gap = {}, {}

    def add(self, c):
        tag = f"{c.path.parent.name}_{c.path.name}"
        self.src[id(c)] = np.load(D.DROOT / "data/cache/PF" / f"src_{tag}.npy")
        self.gap[id(c)] = np.load(D.DROOT / "data/cache/PF" / f"gap_{tag}.npy")
        assert len(self.src[id(c)]) == len(c), tag
        return float((self.src[id(c)] >= 0).mean())

    def __call__(self, c, ids):
        src, B, K = self.src[id(c)][ids], len(ids), self.K
        idx, cat = np.full((B, K), -1, np.int64), np.zeros((B, K), np.int64)
        clk, pos, in_p = np.zeros((B, K), np.int64), np.zeros((B, K), np.float32), np.zeros((B, K), bool)
        cov = np.flatnonzero(src >= 0)
        if len(cov):
            s = src[cov]
            ml = self.mlen[s]
            rows = D.ranges(self.coff[s], ml)
            fi = np.repeat(np.arange(len(cov)), ml)
            y, ps = np.asarray(self.target[rows]) > 0, np.asarray(self.pos[rows]).astype(np.int64)
            order = np.lexsort((ps, ~y, fi))
            rk = np.arange(len(order)) - np.repeat(np.r_[0, np.cumsum(ml)[:-1]], ml)
            keep = rk < K
            r, bi, ki = rows[order][keep], cov[fi[order][keep]], rk[keep]
            idx[bi, ki], cat[bi, ki] = np.asarray(self.cidx[r]), np.asarray(self.cat[r])
            clk[bi, ki], pos[bi, ki], in_p[bi, ki] = y[order][keep], ps[order][keep], True
        T = lambda a: torch.from_numpy(a).to(DEVICE)  # noqa: E731
        return {"P": D._emb(self.E, idx.ravel(), DEVICE).view(B, K, -1), "pm": T(idx >= 0), "in_p": T(in_p), "pclk": T(clk),
                "pcat": T(cat).clamp(0, D.NCAT - 1), "ppos": T(pos), "pgap": T(self.gap[id(c)][ids].astype(np.float32))}


class Neigh:
    """№ 378: держатели кандидата (trank/build_gn.py) для строк батча; user_embedding держателей — таблица кэша A на карте."""

    def __init__(self, K, adj=0, pre="g", U=None):
        p = D.DATASETS["A"]
        self.K, self.adj, self.pre = K, adj, pre             # pre: «g» — граф train с отставанием, «q» — пул лент того же периода
        if U is None:                                         # общая таблица user_embedding: [кэш A, val, test] — 0.4 ГБ на карте
            U = torch.from_numpy(np.concatenate([np.load(q / "user.npy") for q in (p, D.EVAL_CACHE / "val", D.EVAL_CACHE / "test")])).to(DEVICE)
        self.U = U
        self.src = {}
        if adj:                                                                # истории кэша A: строки эмбеддингов событий
            self.hoff = np.r_[0, np.cumsum(np.load(p / "hlen.npy").astype(np.int64))]
            self.hidx, self.E = np.load(p / "hidx.npy", mmap_mode="r"), np.load(p / "emb.npy", mmap_mode="r")

    def add(self, c):
        tag = f"{c.path.parent.name}_{c.path.name}"
        g = tuple(np.load(D.DROOT / "data/cache/GN" / f"{k}_{tag}.npy", mmap_mode="r") for k in (self.pre + "f", self.pre + "m", self.pre + "n"))
        assert len(g[0]) == int(c.mlen.sum()) and g[0].shape[1] >= self.K, "держатели GN не от этого кэша"
        self.src[id(c)] = g
        return float((np.asarray(g[0][:10_000_000, 0]) >= 0).mean())

    def __call__(self, c, ids, in_m):
        gf, gm, gn = self.src[id(c)]
        r, K = c.rows(ids), self.K
        fa = np.asarray(gf[r])[:, :K].astype(np.int64)
        ma = np.asarray(gm[r])[:, :K]
        f = torch.from_numpy(fa).to(DEVICE)
        ok = f >= 0
        U = self.U[f.clamp_min(0)].float()
        U = U / U.norm(dim=-1, keepdim=True).clamp_min(1e-6) * ok[..., None]

        def pad(v):
            o = torch.zeros((*in_m.shape, *v.shape[1:]), dtype=v.dtype, device=DEVICE)
            o[in_m] = v
            return o

        out = {self.pre + "U": pad(U), self.pre + "ok": pad(ok), self.pre + "meta": pad(torch.from_numpy(ma.astype(np.int64)).to(DEVICE)),
               self.pre + "cnt": pad(torch.from_numpy(np.asarray(gn[r]).astype(np.float32)).to(DEVICE))}
        if self.adj:                                                           # события истории держателя рядом с объявлением
            d = np.r_[-np.arange(1, self.adj + 1), np.arange(1, self.adj + 1)]
            row = np.maximum(fa, 0)
            pos = ma[..., 0].astype(np.int64)[..., None] + d                    # [n, K, 2·adj]
            hl = (self.hoff[row + 1] - self.hoff[row])[..., None]
            good = (fa >= 0)[..., None] & (pos >= 0) & (pos < hl)
            e = np.where(good, self.hoff[row][..., None] + pos, 0)
            ix = np.full(e.shape, -1, np.int64)
            ix[good] = np.asarray(self.hidx[np.sort(e[good])])[np.argsort(np.argsort(e[good], kind="stable"), kind="stable")]
            out["gA"] = pad(D._emb(self.E, ix.ravel(), DEVICE).view(*ix.shape, -1))
        return out


class Prep:
    """Ленты -> батч модели: тензоры gather, нормированные признаки X, позиции показа (train)."""

    def __init__(self, scaler=None):
        self.scaler = scaler
        self.sec = 0.0
        self.past = None
        self.ids = {}           # № 1050: id(кэш) -> (номера ID по событиям истории, по строкам кандидатов)
        self.idf = None         # (кэш train, часть пользователя 0 / 1 по лентам) для ID_XFIT
        self.gn = None          # № 378: Neigh — держатели кандидата
        self.gq = None          # № 378: Neigh по пулу лент того же периода
        self.fw = None          # (кэш train, вес ленты) — FEED_W
        self.res = None         # (кэш train, скор по строкам) — RES_T
        self.ne = None          # (кэш train, маска типов более поздних событий по строкам, флаг «есть следующая лента» по лентам)

    @torch.no_grad()
    def __call__(self, c, ids, pos=None, post=None, teach=None):
        t = time.time()
        b = D.gather(c, ids, DEVICE)
        X = dense_inputs(b)
        if self.scaler is not None:
            X = ((X - self.scaler[0]) / self.scaler[1]).clamp(-X_CLAMP, X_CLAMP)
        X = X * b["in_m"][..., None]
        if X_REL:
            w = b["in_m"][..., None].float()
            n = w.sum(1, keepdim=True).clamp_min(1)
            mu = (X * w).sum(1, keepdim=True) / n
            sd = (((X - mu) ** 2 * w).sum(1, keepdim=True) / n).sqrt()
            X = torch.cat([X, ((X - mu) / sd.clamp_min(0.05)).clamp(-X_CLAMP, X_CLAMP) * w], -1)
        if F_ENC:
            fv = b["f"].float()
            lo = torch.tensor([1 / 56, 0.0, 1 / 62, 1 / 64, 0.0], device=fv.device)
            hi = torch.tensor([55 / 56, 63 / 64, 61 / 62, 63 / 64, 61 / 62], device=fv.device)
            k = torch.arange(F_ENC, device=fv.device).float()
            ple = (fv[..., None] * F_ENC - k).clamp(0, 1).flatten(-2)
            X = torch.cat([X, (ple, (fv <= lo + 1e-6).float(), (fv >= hi - 1e-6).float())[0], (fv <= lo + 1e-6).float(), (fv >= hi - 1e-6).float()], -1)
            X = X * b["in_m"][..., None]
        out = {k: b[k] for k in KEEP}
        if "ivc" in b:
            out["ivc"], out["ivh"] = b["ivc"], b["ivh"]
        out["X"] = X
        if id(c) in self.ids:
            idh, idc = self.ids[id(c)]
            hr = D.ranges(c.hoff[ids], np.minimum(c.hlen[ids], D.SIM_HIST))
            for k, a, r, m in (("hid_h", idh, hr, b["in_h"]), ("cid_h", idc, c.rows(ids), b["in_m"])):
                p = torch.zeros(m.shape, dtype=torch.long, device=DEVICE)
                p[m] = torch.from_numpy(np.asarray(a[r]).astype(np.int64)).to(DEVICE)
                out[k] = p
            if self.idf is not None and c is self.idf[0]:
                out["idf"] = torch.from_numpy(self.idf[1][ids]).to(DEVICE)
        if self.past is not None:
            out |= self.past(c, ids)
        if self.gn is not None:
            out |= self.gn(c, ids, b["in_m"])
        if self.gq is not None:
            out |= self.gq(c, ids, b["in_m"])
        if self.ne is not None and c is self.ne[0]:
            p = torch.zeros(b["in_m"].shape, dtype=torch.long, device=DEVICE)
            p[b["in_m"]] = torch.from_numpy(np.asarray(self.ne[1][c.rows(ids)]).astype(np.int64)).to(DEVICE)
            out["ne"], out["ne_has"] = p, torch.from_numpy(self.ne[2][ids]).to(DEVICE)
        if HOLD_W > 0:
            out["hold"] = (b["pack"][..., 8] > 0).float()        # pack: 0–7 совместные появления, 8 — o_users (H32)
        if self.fw is not None and c is self.fw[0]:
            out["fw"] = torch.from_numpy(self.fw[1][ids].astype(np.float32)).to(DEVICE)
        if self.res is not None and c is self.res[0]:
            p = torch.zeros(b["in_m"].shape, device=DEVICE)
            p[b["in_m"]] = torch.from_numpy(np.asarray(self.res[1][c.rows(ids)]).astype(np.float32)).to(DEVICE)
            out["res"] = p
        if pos is not None:
            p = torch.zeros(b["in_m"].shape, device=DEVICE)
            p[b["in_m"]] = torch.from_numpy(np.asarray(pos[c.rows(ids)]).astype(np.float32)).to(DEVICE)
            out["pos"] = p
        if teach is not None:
            p = torch.zeros(b["in_m"].shape, device=DEVICE)
            p[b["in_m"]] = torch.from_numpy(np.asarray(teach[c.rows(ids)]).astype(np.float32)).to(DEVICE)
            out["teach"] = p
        if post is not None:
            out["post"] = torch.from_numpy(post[ids].astype(np.float32)).to(DEVICE)
        self.sec += time.time() - t
        return out


_FD = {}


def advise(c, ids, extra=()):
    """Просит ядро заранее прочитать с диска строки лент ids (posix_fadvise WILLNEED) во всех mmap-массивах кэша.
    Весь train (признаки ~115 ГБ) не помещается в страничный кэш, и без подсказки поток подготовки ждёт диск на каждой
    странице по очереди; с подсказкой ядро читает куски батча параллельно, пока готовятся предыдущие батчи."""
    hl = np.minimum(c.hlen[ids], D.SIM_HIST)
    cand = [c.cidx, c.f, c.cat, c.target, getattr(c, "pack", None), getattr(c, "h2", None), *getattr(c, "h3", {}).values(), *extra]
    hist = [c.hidx, c.hcat, c.hsrc, c.hev]
    for arrs, st, n in ((cand, c.coff[ids], c.mlen[ids]), (hist, c.hoff[ids], hl)):
        for a in arrs:
            if not isinstance(a, np.memmap):
                continue
            fd = _FD.get(a.filename)
            if fd is None:
                fd = _FD.setdefault(a.filename, os.open(a.filename, os.O_RDONLY))
            rb = a.dtype.itemsize * int(np.prod(a.shape[1:], dtype=np.int64))
            for s, k in zip((a.offset + st.astype(np.int64) * rb).tolist(), (n.astype(np.int64) * rb).tolist()):
                if k:
                    os.posix_fadvise(fd, s, k, os.POSIX_FADV_WILLNEED)


def plan_batches(c, ids, rng):
    """Ленты -> батчи: группы по длине ленты (кратной 16), в батче ≤ MAX_FEEDS лент и ≤ MAX_CAND кандидатов с добивкой."""
    ids = np.asarray(ids)
    pad = (np.ceil(c.mlen[ids] / 16) * 16).astype(np.int64)
    perm = rng.permutation(len(ids))
    out = []
    for p in np.unique(pad):
        g = ids[perm[pad[perm] == p]]
        cap = int(max(1, min(MAX_FEEDS, MAX_CAND // p)))
        out += [np.sort(g[s:s + cap]) for s in range(0, len(g), cap)]
    return [out[i] for i in rng.permutation(len(out))]


def fit_scaler(c, ids, prep):
    rng = np.random.default_rng(SEED)
    ids = np.sort(rng.choice(ids, min(SCALER_FEEDS, len(ids)), replace=False)) if SCALER_FEEDS else ids
    n, s, q = 0.0, 0.0, 0.0
    for bid in plan_batches(c, ids, rng):
        b = prep(c, bid)
        v = b["X"][b["in_m"]].double()
        n, s, q = n + len(v), s + v.sum(0), q + (v * v).sum(0)
    mean = s / n
    std = (q / n - mean * mean).clamp_min(0).sqrt()
    std = torch.where(std < 1e-6, torch.ones_like(std), std)
    return mean.float(), std.float()


START = [0]                 # шаг чекпойнта INIT


def stream(c, tr_ids, rnd_ids, total, pos, post, prep, q, stop, teach=None, va=None, val_ids=(), kd=(), ps=()):
    """Фоновый поток: готовит батчи шагов обучения в очередь (PREP_THREADS потоков, порядок батчей сохраняется).
    В остывании с вероятностью RANDOM_SHARE батч шага берётся из найденных случайных лент."""
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor

    def task(bid, is_rnd):
        b = prep(c, bid, pos, post, teach)
        b["is_rnd"] = is_rnd
        return b

    def task_val(bid):      # лента val: случайный порядок (post = 1 выключает вспомогательный лосс), учителя нет
        b = prep(va, bid)
        b["pos"] = torch.zeros(b["in_m"].shape, device=DEVICE)
        b["post"] = torch.ones(len(bid), device=DEVICE)
        b["is_rnd"] = True
        return b

    def task_kd(k, bid):    # лента val / test без меток: цель — скоры пула (KD_RUNS), вспомогательного лосса нет
        c2, _, t2 = kd[k]
        b = prep(c2, bid, None, None, t2)
        b["pos"] = torch.zeros(b["in_m"].shape, device=DEVICE)
        b["post"] = torch.ones(len(bid), device=DEVICE)
        b["is_rnd"] = True
        b["kd"] = True
        return b

    def task_ps(k, bid):    # лента val / test без меток: только псевдо-лента из её истории
        b = prep(ps[k][0], bid)
        b["y"] = torch.zeros_like(b["y"])
        b["pos"] = torch.zeros(b["in_m"].shape, device=DEVICE)
        b["post"] = torch.ones(len(bid), device=DEVICE)
        b["is_rnd"], b["ps_only"] = True, True
        return b

    try:
        rp, pq = np.random.default_rng([SEED * 1000 + 5, START[0]]), []
        rng = np.random.default_rng([SEED * 1000 + 1, START[0]])   # после INIT порядок батчей не повторяет первые эпохи
        rr = np.random.default_rng([SEED * 1000 + 2, START[0]])
        cool_start = int(total * (1 - COOL))
        rv = np.random.default_rng([SEED * 1000 + 3, START[0]])
        rk = np.random.default_rng([SEED * 1000 + 4, START[0]])
        rnd, vb, kb, step, futs = [], [], [], 0, deque()
        with ThreadPoolExecutor(max_workers=PREP_THREADS) as ex:
            while step < total and not stop.is_set():
                for bid in plan_batches(c, tr_ids, rng):
                    if step >= total or stop.is_set():
                        break
                    is_rnd = False
                    if step >= cool_start and len(rnd_ids) and rr.random() < RANDOM_SHARE:
                        if not rnd:
                            rnd = plan_batches(c, rnd_ids, rr)
                        bid, is_rnd = rnd.pop(), True
                    if len(ps) and rp.random() < PSEUDO_SHARE:
                        if not pq:
                            pq = [(k, x) for k, (c2, i2) in enumerate(ps) for x in plan_batches(c2, i2, rp)]
                            pq = [pq[j] for j in rp.permutation(len(pq))]
                        futs.append(ex.submit(task_ps, *pq.pop()))
                    elif len(kd) and rk.random() < KD_SHARE:
                        if not kb:
                            kb = [(k, x) for k, (c2, i2, _) in enumerate(kd) for x in plan_batches(c2, i2, rk)]
                            kb = [kb[j] for j in rk.permutation(len(kb))]
                        futs.append(ex.submit(task_kd, *kb.pop()))
                    elif len(val_ids) and rv.random() < VAL_SHARE:
                        if not vb:
                            vb = plan_batches(va, val_ids, rv)
                        futs.append(ex.submit(task_val, vb.pop()))
                    else:
                        if ADVISE:
                            advise(c, bid, [a for a in (pos, teach) if a is not None])
                        futs.append(ex.submit(task, bid, is_rnd))
                    step += 1
                    if len(futs) >= PREFETCH:
                        q.put(futs.popleft().result())
            while futs and not stop.is_set():
                q.put(futs.popleft().result())
        q.put(None)
    except BaseException as e:  # noqa: BLE001  ошибка потока должна дойти до основного
        q.put(e)


# ---------------------------------------------------------------- лосс и оценка

def feed_ce(score, target, mask):
    """Перекрёстная энтропия softmax по ленте к распределению target (нулевому вне mask); по одному числу на ленту."""
    lp = F.log_softmax(score.float().masked_fill(~mask, -1e9), -1)
    return -(target * lp).masked_fill(~mask, 0.0).sum(-1)


@torch.no_grad()
def predict(model, c, ids, prep, domain_of=None):
    """Скоры всех кандидатов лент ids в порядке c.flat_meta(ids)."""
    model.eval()
    ids = np.asarray(ids)
    ml = c.mlen[ids]
    off = np.r_[0, np.cumsum(ml)]
    out = np.zeros(int(off[-1]), np.float32)
    order = np.argsort(ml, kind="stable")
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and (j - i + 1) * ml[order[j]] <= EVAL_CAND and j - i < 2048:
            j += 1
        sel = order[i:j]
        b = prep(c, ids[sel])
        dom = None if domain_of is None else torch.from_numpy(domain_of[ids[sel]]).to(DEVICE)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=AMP):
            s, _ = model(b, b["X"], dom)
        out[D.ranges(off[sel], ml[sel])] = s[b["in_m"]].float().cpu().numpy()
        i = j
    model.train()
    return out


def ndcg_of(c, ids, s):
    f, it, y = c.flat_meta(ids)
    nd = ndcg_per_feed(f, s.astype(np.float64), y)
    return f, it, y, nd


def tsv_row(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_suffix(".lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        rows, header = [], []
        if path.exists():
            with path.open(newline="", encoding="utf-8") as fh:
                rd = csv.DictReader(fh, delimiter="\t")
                rows, header = list(rd), list(rd.fieldnames or [])
        cols = header + [k for k in row if k not in header]
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, cols, delimiter="\t", lineterminator="\n", restval="")
            w.writeheader()
            w.writerows(rows + [{k: str(v).replace("\t", " ") for k, v in row.items()}])


# ---------------------------------------------------------------- основной цикл

def main():
    t0 = time.time()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    name = NAME or f"{DATASET}_w{WIDTH}_{time.strftime('%m%d_%H%M%S')}"
    out = RUNS / name
    out.mkdir(parents=True, exist_ok=True)
    cfg = {k: v for k, v in globals().items() if k.isupper() and k not in ("HERE", "RUNS", "KEEP", "H2")
           and isinstance(v, (int, float, str, bool, list, tuple, type(None)))}
    log(f"прогон {name} -> {out}")
    infer = INFER is True or (INFER == "auto" and (out / "model.pt").exists())
    ck_inf = None
    if infer:
        assert (out / "model.pt").exists(), f"INFER=True, но нет {out / 'model.pt'}"
        assert EMA == 0, "в model.pt — веса без усреднения EMA: скоры из него не равны скорам обучения"
        ck_inf = torch.load(out / "model.pt", map_location=DEVICE, weights_only=True)
        diff = {k: (ck_inf["config"].get(k), v) for k, v in cfg.items() if k in INFER_SAME and ck_inf["config"].get(k) != v}
        assert not diff, f"настройки входа или архитектуры не совпадают с model.pt (в model.pt, сейчас): {diff}"
        log(f"есть {out / 'model.pt'}: обучения нет, скоры считаются из него")
    log("настройки:", json.dumps(cfg, ensure_ascii=False, default=str))

    D.PACK_TAG = PACK_TAG
    D.USE_PACK = "pack" in DENSE
    D.USE_H2 = any(g in D.H2_GROUPS for g in DENSE)
    D.USE_H3 = [g for g in DENSE if g in D.H3_GROUPS]
    D.USE_IV, D.IV_KIND = IV > 0, IV_KIND
    tr, va = D.load_split("train", DATASET), D.load_split("val")
    te = D.load_split("test") if PREDICT_TEST else None
    if D.USE_H2:
        assert tr.h2 is not None and va.h2 is not None, "нет кэша heur2 (data/cache/H2F) для сплита"
    pos = np.load(tr.path / "pos.npy", mmap_mode="r") if AUX_HEAD else None  # trank/build_pos.py
    if EMB_RAM:
        tr.E = np.ascontiguousarray(tr.E)
        log(f"эмбеддинги train в памяти: {tr.E.nbytes / 2**30:.1f} ГБ")
    teach = np.load(TEACHER, mmap_mode="r") if TEACHER and not infer else None
    assert teach is None or teach.shape == (int(tr.mlen.sum()),), "TEACHER не от этого кэша train"
    dom, post = D.train_meta(tr)
    usable = (tr.npos > 0) & (tr.nneg > 0)
    hold = np.isin(tr.h250, HOLDOUT_H250)
    tr_ids, ho_ids, tv_ids = np.flatnonzero(usable & ~hold), np.flatnonzero(usable & hold), None
    if len(TVAL_DAYS):
        before = dom < min(TVAL_DAYS)
        tv_ids = np.flatnonzero(usable & np.isin(dom, list(TVAL_DAYS)) & (post > TVAL_POST))
        tr_ids, ho_ids = np.flatnonzero(usable & ~hold & before), np.flatnonzero(usable & hold & before)
    if FOLD:
        out_fold = D.train_fold(tr, FOLD[1]) == FOLD[0]
        tr_ids = tr_ids[~out_fold[tr_ids]]
        log(f"FOLD {FOLD}: вне обучения {int(out_fold.sum()):,} лент части {FOLD[0]}, в обучении {len(tr_ids):,}")
    if TRAIN_BACK:
        g = next(g for g in DENSE if g.startswith("h3_lg"))
        back = np.asarray(tr.h3[g][tr.coff[:-1], 1]) < 0.5     # флаг окна одинаков у всех строк ленты
        tr_ids = tr_ids[back[tr_ids]]
        log(f"TRAIN_BACK: лент с окном назад {len(tr_ids):,}, по дням {dict(zip(*np.unique(dom[tr_ids], return_counts=True)))}")
    if VIEW_MAX or DROP_RANDOM:
        if VIEW_MAX:
            c1 = np.zeros(len(tr), np.int64)
            for s0 in range(0, len(tr), 200_000):  # по кускам: у A сотни миллионов событий
                e0 = min(s0 + 200_000, len(tr))
                v = (np.asarray(tr.hev[tr.hoff[s0]:tr.hoff[e0]]) == 1).astype(np.int32)
                c1[s0:e0] = np.add.reduceat(np.r_[v, 0], tr.hoff[s0:e0] - tr.hoff[s0]) * (tr.hlen[s0:e0] > 0)
            keep = c1 <= VIEW_MAX
        else:
            keep = np.random.default_rng(SEED + 77).random(len(tr)) >= DROP_RANDOM
        n0 = len(tr_ids)
        tr_ids = tr_ids[keep[tr_ids]]
        log(f"{'VIEW_MAX ' + str(VIEW_MAX) if VIEW_MAX else 'DROP_RANDOM ' + str(DROP_RANDOM)}: лент в обучении {n0:,} -> {len(tr_ids):,} (убрано {1 - len(tr_ids) / n0:.4f})")
    if TRAIN_FEEDS_LIMIT:
        tr_ids = np.sort(np.random.default_rng(SEED).choice(tr_ids, min(TRAIN_FEEDS_LIMIT, len(tr_ids)), replace=False))
    rnd_ids = tr_ids[post[tr_ids] > 0.5]
    if ONLY_RANDOM:
        tr_ids = rnd_ids
    dom_tr = (post > 0.5).astype(np.int64) if (DOMAIN or DOM_LIN) else None
    dom_ev = (lambda c: np.ones(len(c), np.int64)) if (DOMAIN or DOM_LIN) else (lambda c: None)
    for nm, c, ids in (("train", tr, tr_ids), ("  случайные", tr, rnd_ids), ("holdout", tr, ho_ids), ("val", va, np.arange(len(va)))) + (
            (("tval", tr, tv_ids),) if tv_ids is not None else ()):
        log(f"{nm:12s} лент {len(ids):>9,}  кандидатов {int(c.mlen[ids].sum()):>12,}  позитивов {int(c.npos[ids].sum()):>10,}")

    prep = Prep()
    if RES_T and not infer:
        r = np.load(RES_T).astype(np.float32)
        assert r.shape == (int(tr.mlen.sum()),), "RES_T не от этого кэша train"
        prep.res = (tr, r)
        log(f"ученик на остатке: RES_T {RES_T}, RES_A {RES_A}, std скора {r[:2_000_000].std():.3f}")
    if FEED_W:
        w = np.load(FEED_W).astype(np.float32)
        assert len(w) == len(tr.mlen), "FEED_W не от этого кэша"
        prep.fw = (tr, w)
        log(f"веса лент FEED_W: среднее по обучающим {w[tr_ids].mean():.3f}, квантили 1/50/99% " + " / ".join(f"{q:.2f}" for q in np.quantile(w[tr_ids], [0.01, 0.5, 0.99])))
    ts = time.time()
    prep.scaler = None
    xr, fe = X_REL, F_ENC
    globals()["X_REL"], globals()["F_ENC"] = False, 0      # нормировка считается по сырым столбцам, добавки идут после неё
    if infer:
        mean, std = ck_inf["mean"].float().to(DEVICE), ck_inf["std"].float().to(DEVICE)   # нормировка — из model.pt
    else:
        mean, std = fit_scaler(tr, tr_ids, prep)
    globals()["X_REL"], globals()["F_ENC"] = xr, fe
    prep.scaler = (mean, std)
    if NEXT_W > 0:
        tag = f"{tr.path.parent.name}_{tr.path.name}"
        prep.ne = (tr, np.load(D.DROOT / "data/cache/NE" / f"ne_{tag}.npy", mmap_mode="r"), np.load(D.DROOT / "data/cache/NE" / f"ne_has_{tag}.npy"))
        assert len(prep.ne[1]) == int(tr.mlen.sum()) and len(prep.ne[2]) == len(tr), "метки NE не от этого кэша train"
        log(f"более поздние события: лент train со следующей лентой {prep.ne[2][tr_ids].mean():.3f}")
    if PAST:
        prep.past = Past(PAST)
        if DATASET == "A":
            prep.past.E = tr.E
        log("прошлая лента пользователя: до " + str(PAST) + " показов; покрытие лент — " + ", ".join(
            f"{c.name} {prep.past.add(c):.3f}" for c in (tr, va) + ((te,) if te is not None else ())))
    if GN:
        prep.gn = Neigh(GN, GN_ADJ)
        log(f"графовый блок: до {GN} держателей кандидата, соседних событий держателя ±{GN_ADJ}; доля строк с держателем — " + ", ".join(
            f"{c.name} {prep.gn.add(c):.3f}" for c in (tr, va) + ((te,) if te is not None else ())))
    if GN_POOL:
        prep.gq = Neigh(GN_POOL, 0, "q", prep.gn.U if prep.gn is not None else None)
        log(f"графовый блок по пулу лент того же периода: до {GN_POOL} держателей; доля строк с держателем — " + ", ".join(
            f"{c.name} {prep.gq.add(c):.3f}" for c in (tr, va) + ((te,) if te is not None else ())))
    n_id = 0
    if IDE:
        n_id = len(np.load(D.DROOT / "data/cache/ID" / f"vocab_m{ID_MIN}.npy", mmap_mode="r"))
        cov = []
        for c in (tr, va) + ((te,) if te is not None else ()):
            tag = f"{c.path.parent.name}_{c.path.name}"
            idh, idc = (np.load(D.DROOT / "data/cache/ID" / f"id{k}_m{ID_MIN}_{tag}.npy", mmap_mode="r") for k in "hc")
            assert len(idh) == int(c.hlen.sum()) and len(idc) == int(c.mlen.sum()), "номера ID не от этого кэша"
            prep.ids[id(c)] = (idh, idc)
            cov.append(f"{c.name} {float((np.asarray(idh[:20_000_000]) > 0).mean()):.3f} / {float((np.asarray(idc[:20_000_000]) > 0).mean()):.3f}")
        if ID_XFIT:
            prep.idf = (tr, D.train_fold(tr, 2))
        log(f"ID объявлений: словарь {n_id:,}, размерность {IDE}, сторона {ID_SIDE}; доля событий истории / кандидатов с ID — " + ", ".join(cov))
    log(f"признаки: {len(DENSE)} групп, {x_dim()} столбцов; нормировка по {min(SCALER_FEEDS or len(tr_ids), len(tr_ids)):,} лентам за {time.time() - ts:.0f} с")

    sys.modules[TRank.__module__].ACT, sys.modules[TRank.__module__].NORM = ACT, NORM
    model = TRank(x_dim(), d=WIDTH, heads=HEADS, layers=LAYERS, dropout=DROPOUT, retrieval=RETRIEVAL, cand_attn=CAND_ATTN,
                  cos_bias=COS_BIAS, gates=GATES, aux_head=AUX_HEAD, domain=DOMAIN, topk=TOPK, dom_lin=DOM_LIN, cc_bias=CC_BIAS,
                  hist_layers=HIST_LAYERS, num_emb=NUM_EMB, x_layers=X_LAYERS, retr_sig=RETR_SIG, iv_dim=IV, memb=MEMB_W > 0, past=PAST > 0, hold=HOLD_W > 0, nxt=NEXT_W > 0,
                  id_buckets=n_id, id_dim=IDE or 32, id_cand="c" in ID_SIDE, id_cdet=ID_CDET, id_drop=ID_DROP, id_xfit=ID_XFIT, gn=GN > 0, gn_adj=GN_ADJ, gn_lean=GN_LEAN, gn_pool=GN_POOL > 0, ff_mult=FF_MULT).to(DEVICE)
    if LOSS == "cebce":
        torch.nn.init.constant_(model.head[-1].bias, -4.0)   # softmax к сдвигу скора безразличен, BCE — нет: старт около базовой доли кликов
    n_par = sum(p.numel() for p in model.parameters())
    mu, rest = split_params(model)
    ck = torch.load(INIT, map_location=DEVICE, weights_only=True) if INIT and not infer else None
    # части типа ленты, которых нет в чекпойнте INIT (нулевые в начале), учит отдельный AdamW: состояние прежних оптимизаторов грузится как есть
    fresh = [p for n, p in model.named_parameters() if ck is not None and n in ("domain.weight", "lin_r.weight") and n not in ck["state"]]
    rest = [p for p in rest if not any(p is q for q in fresh)]
    decay, plain = [p for p in rest if p.ndim >= 2], [p for p in rest if p.ndim < 2]
    if model.id_emb is not None:                       # таблица ID — без затухания весов: строки обновляются редко
        tabs = [e.weight for e in (model.id_emb, model.id_emb2) if e is not None]
        decay = [p for p in decay if not any(p is t for t in tabs)]
        plain += tabs
    opts = []
    if OPT == "muon":
        opts.append(torch.optim.Muon(mu, lr=LR, weight_decay=WD, momentum=MU_MOM, nesterov=True, adjust_lr_fn="match_rms_adamw"))
        opts.append(torch.optim.AdamW([{"params": decay, "weight_decay": WD}, {"params": plain, "weight_decay": 0.0}], lr=LR, betas=(0.9, 0.98)))
    else:
        opts.append(torch.optim.AdamW([{"params": mu + decay, "weight_decay": WD}, {"params": plain, "weight_decay": 0.0}], lr=LR, betas=(0.9, 0.98)))
    if INIT and not infer:
        miss = model.load_state_dict(ck["state"], strict=not fresh)
        assert not fresh or (set(miss.missing_keys) <= {"domain.weight", "lin_r.weight"} and not miss.unexpected_keys), miss
        for o, st in zip(opts, ck.get("opts", [])):
            o.load_state_dict(st)
        if fresh:
            opts.append(torch.optim.AdamW(fresh, lr=LR, weight_decay=0.0, betas=(0.9, 0.98)))
        sc = ck if "mean" in ck else torch.load(Path(INIT).parent / "model.pt", map_location="cpu", weights_only=True)
        mean, std = sc["mean"].float().to(mean.device), sc["std"].float().to(mean.device)   # нормировка — та же, что у исходного прогона
        prep.scaler = (mean, std)
        START[0] = int(ck.get("step", 0))
        log(f"начало с {INIT} (состояние оптимизаторов: {'да' if ck.get('opts') else 'нет'}, шаг {START[0]:,})")
    if INIT_W and not infer:
        sd, own = torch.load(INIT_W, map_location=DEVICE, weights_only=True)["state"], model.state_dict()
        take = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape and not k.startswith(tuple(INIT_SKIP) or ("\0",))}
        model.load_state_dict(take, strict=False)
        log(f"веса из {INIT_W}: взято {len(take)} из {len(own)} тензоров; не взяты: {sorted(set(own) - set(take))[:12]}")
    if infer:
        model.load_state_dict(ck_inf["state"])
        hist, step, first_loss, sec_fit = [], 0, None, 0.0
        log(f"TRank: параметров {n_par:,}; веса из model.pt")
    else:
        spe = len(plan_batches(tr, tr_ids, np.random.default_rng(0)))
        total = spe * EPOCHS
        log(f"TRank: параметров {n_par:,} (Muon {sum(p.numel() for p in mu):,} в {len(mu)} матрицах); шагов в эпохе {spe:,}, всего {total:,}; "
            f"оптимизатор {OPT}, шаг {LR}")

        q, stop = queue.Queue(maxsize=2), threading.Event()
        val_ids = np.flatnonzero(np.isin(D.val_days(va), list(VAL_FIT)) & (va.npos > 0) & (va.nneg > 0)) if len(VAL_FIT) else ()
        if len(VAL_FIT):
            log(f"VAL_FIT: в обучении ленты val дней {list(VAL_FIT)} — {len(val_ids):,} лент, доля шагов {VAL_SHARE}; "
                f"честная оценка только по остальным дням val")
        kd = []
        for sp in KD_SPLITS:
            c2 = va if sp == "val" else (te if te is not None else D.load_split("test"))
            a2 = np.arange(len(c2))
            f2, i2, _ = c2.flat_meta(a2)
            assert np.array_equal(c2.rows(a2), np.arange(len(f2))), "строки сплита не подряд"
            acc = np.zeros(len(f2), np.float64)
            for r in KD_RUNS:
                pr = pl.read_parquet(Path(__file__).resolve().parents[1] / "runs/trank" / r / f"{sp}_pred.parquet")
                assert np.array_equal(pr["feed_id"].to_numpy(), f2) and np.array_equal(pr["item_id"].to_numpy(), i2), f"{r}: строки {sp}_pred не в порядке кэша"
                acc += pr["score"].to_numpy()
            kd.append((c2, np.flatnonzero(c2.mlen > 1), (acc / len(KD_RUNS)).astype(np.float32)))
            log(f"KD {sp}: {len(kd[-1][1]):,} лент без меток, учитель — {len(KD_RUNS)} прогонов, доля шагов {KD_SHARE}")
        assert not KD_SPLITS or KD_RUNS, "KD_SPLITS без KD_RUNS"
        ps_src = []
        for sp in PSEUDO_SPLITS:
            c2 = va if sp == "val" else (te if te is not None else D.load_split("test"))
            ps_src.append((c2, np.flatnonzero((c2.mlen > 8) & (c2.hlen > 8))))
            log(f"PSEUDO {sp}: {len(ps_src[-1][1]):,} лент, только псевдо-лосс, доля шагов {PSEUDO_SHARE}")
        th = threading.Thread(target=stream, args=(tr, tr_ids, rnd_ids, total, pos, post, prep, q, stop, teach, va, val_ids, kd, ps_src), daemon=True)
        th.start()
        hist, step, wait, run_loss, run_aux, run_n, tl = [], 0, 0.0, 0.0, 0.0, 0, time.time()
        pgen = torch.Generator(device=DEVICE)
        pgen.manual_seed(SEED + 11)
        ema = {k_: v_.detach().clone() for k_, v_ in model.state_dict().items()} if EMA > 0 else None
        first_loss = None
        run_below, run_memb = 0.0, 0.0
        model.train()
        while True:
            tw = time.time()
            b = q.get()
            wait += time.time() - tw
            if b is None:
                break
            if isinstance(b, BaseException):
                raise b
            lr = lr_at(step, total, LR, WARMUP, COOL, LR_FLOOR)
            for o in opts:
                for g in o.param_groups:
                    g["lr"] = lr
            cool = max(0.0, min(1.0, (lr / LR - LR_FLOOR) / (1 - LR_FLOOR))) if step >= int(total * (1 - COOL)) else 1.0
            aux_w = AUX_W[1] + (AUX_W[0] - AUX_W[1]) * cool
            im, y = b["in_m"], b["y"]
            d_in = (b["post"] > 0.5).long() if (DOMAIN or DOM_LIN) else None
            in_h0 = b["in_h"]
            if HIST_DROP > 0:
                b["in_h"] = in_h0 & (torch.rand(in_h0.shape, device=DEVICE) >= HIST_DROP)
            if CAND_DROP > 0 and not b.get("kd"):
                im = im & ((torch.rand(im.shape, device=DEVICE) >= CAND_DROP) | (y > 0))
                b["in_m"] = im
            if X_DROP > 0:
                b["X"] = b["X"] * (torch.rand(b["X"].shape, device=DEVICE) >= X_DROP)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=AMP):
                s, a = model(b, b["X"], d_in, want_aux=AUX_HEAD)
            s2 = None
            if RDROP > 0 and LOSS == "ce" and not (b.get("kd") or b.get("ps_only")):
                if HIST_DROP > 0:
                    b["in_h"] = in_h0 & (torch.rand(in_h0.shape, device=DEVICE) >= HIST_DROP)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=AMP):
                    s2, _ = model(b, b["X"], d_in, want_aux=False)
            tgt = y / y.sum(-1, keepdim=True).clamp_min(1)
            if b.get("kd"):
                tgt = F.softmax(b["teach"].masked_fill(~im, -1e9), -1)
            elif "teach" in b:
                tgt = (1 - TEACHER_W) * tgt + TEACHER_W * F.softmax(b["teach"].masked_fill(~im, -1e9), -1)
            if b.get("ps_only"):
                loss = (s.float() * 0).sum()
            elif LOSS in ("lambda", "bpr") and not b.get("kd"):
                loss = lambda_loss(s, y, im).sum() / MAX_FEEDS
                if CE_W > 0:
                    loss = loss + CE_W * feed_ce(s, tgt, im).sum() / MAX_FEEDS
            else:
                fw = (torch.log2(1.0 + b["nm"].float()) / 6.0223678) ** (-LEN_W) if LEN_W else 1.0
                s_l = s
                if NEG_BELOW_W < 1.0 and not b.get("kd"):
                    last = (b["pos"] * (y > 0)).amax(-1, keepdim=True)                       # позиция последнего клика ленты
                    below = im & (y < 0.5) & (b["pos"] > last) & (b["post"] < 0.5)[:, None]
                    s_l = s.float() + math.log(max(NEG_BELOW_W, 1e-6)) * below
                    run_below += float(below.sum()) / max(float(im.sum()), 1.0)
                if FOCAL and not b.get("kd"):
                    with torch.no_grad():
                        p_hit = (F.softmax(s.float().masked_fill(~im, -1e9), -1) * (y > 0)).sum(-1)
                        w_f = (1.0 - p_hit).clamp_min(0.05) ** FOCAL
                        w_f = w_f / w_f.mean().clamp_min(1e-6)
                    fw = fw * w_f
                if "res" in b and not b.get("kd"):
                    s_l = s_l.float() + RES_A * b["res"]
                ce = feed_ce(s_l, tgt, im)
                if "fw" in b and not b.get("kd"):
                    fw = fw * b["fw"]
                if s2 is not None:
                    lp1 = F.log_softmax(s.float().masked_fill(~im, -1e9), -1)
                    lp2 = F.log_softmax(s2.float().masked_fill(~im, -1e9), -1)
                    kl = 0.5 * ((lp1.exp() - lp2.exp()) * (lp1 - lp2)).masked_fill(~im, 0.0).sum(-1)
                    ce = 0.5 * (ce + feed_ce(s2, tgt, im)) + RDROP * kl
                loss = (ce * fw).sum() / MAX_FEEDS
                if LOSS == "cebce" and not b.get("kd"):
                    loss = loss + BCE_W * (F.binary_cross_entropy_with_logits(s.float(), y, reduction="none") * im).sum() / MAX_FEEDS
            if (PSEUDO_W > 0 and not b.get("kd")) or b.get("ps_only"):
                pb = PS.make(b, pgen, s.shape[-1] * 0 + x_dim(), neg=PSEUDO_NEG, k_max=PSEUDO_K, src_only=1, type_only=1, neg_src="feed")
                if pb["y"].shape[0] > 0:
                    if PSEUDO_X:
                        with torch.no_grad():
                            pb["X"] = pseudo_x(pb, prep.scaler)
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=AMP):
                        ps_, _ = model(pb, pb["X"], None if d_in is None else torch.ones(pb["y"].shape[0], dtype=torch.long, device=DEVICE))
                    pw = 1.0 if b.get("ps_only") else PSEUDO_W * (1.0 if PSEUDO_COOL else cool)
                    loss = loss + pw * feed_ce(ps_, pb["y"], pb["in_m"]).sum() / MAX_FEEDS
            if MEMB_W > 0 and model.memb_out is not None and not (b.get("kd") or b.get("ps_only")):
                lab = (b["post"] < 0.5).float()[:, None].expand_as(y)                         # 1 — лента прода, 0 — случайная
                lm = (F.binary_cross_entropy_with_logits(model.memb_out, lab, reduction="none") * im).sum(-1) / im.sum(-1).clamp_min(1)
                loss = loss + MEMB_W * lm.sum() / MAX_FEEDS
                run_memb += lm.mean().item()
            if HOLD_W > 0 and model.hold_out is not None and not (b.get("kd") or b.get("ps_only")):
                lh = (F.binary_cross_entropy_with_logits(model.hold_out, b["hold"], reduction="none") * im).sum(-1) / im.sum(-1).clamp_min(1)
                loss = loss + HOLD_W * lh.sum() / MAX_FEEDS
                run_memb += lh.mean().item()
            if NEXT_W > 0 and "ne" in b and model.next_out is not None:
                for j, t in enumerate(((b["ne"] > 0).float(), ((b["ne"] & ~2) > 0).float())):   # любое событие; событие типа не 1
                    n = t.sum(-1)
                    ln = feed_ce(model.next_out[..., j], t / n[:, None].clamp_min(1), im) * ((n > 0) & b["ne_has"])
                    loss = loss + NEXT_W * ln.sum() / MAX_FEEDS
                    run_memb += ln.sum().item() / max(float(((n > 0) & b["ne_has"]).sum()), 1.0) / 2
            la = torch.zeros((), device=DEVICE)
            if a is not None:
                t = F.softmax((-b["pos"] / AUX_TAU).masked_fill(~im, -1e9), -1)
                la = (feed_ce(a, t, im) * (1 - b["post"])).sum() / MAX_FEEDS
            for o in opts:
                o.zero_grad(set_to_none=True)
            (loss + aux_w * la).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            for o in opts:
                o.step()
            if EMA > 0:
                with torch.no_grad():
                    dk = min(EMA, (1 + step) / (10 + step))
                    for k_, v_ in model.state_dict().items():
                        if v_.dtype.is_floating_point:
                            ema[k_].mul_(dk).add_(v_.detach(), alpha=1 - dk)
            nb = im.shape[0]
            run_loss += loss.item() * MAX_FEEDS
            run_aux += la.item() * MAX_FEEDS
            run_n += nb
            step += 1
            if step % LOG_EVERY == 0 or step == total:
                torch.cuda.synchronize()
                dt = time.time() - tl
                ml = run_loss / run_n
                first_loss = ml if first_loss is None else first_loss
                log(f"шаг {step:>6}/{total}  эпоха {step / spe:5.2f}  лосс {ml:.4f}  всп. {run_aux / run_n:.4f}  шаг обучения {lr:.2e}  "
                    f"{LOG_EVERY / dt if step % LOG_EVERY == 0 else 0:5.2f} шаг/с  ожидание данных {wait / dt:4.0%}  подготовка батча {prep.sec / max(step, 1) * 1000:4.0f} мс  "
                    f"GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} ГБ")
                if NEG_BELOW_W < 1.0 or MEMB_W > 0 or HOLD_W > 0 or NEXT_W > 0:
                    log(f"    доля строк ниже последнего клика (прод) {run_below / LOG_EVERY:.3f}  BCE отбора {run_memb / LOG_EVERY:.4f}")
                    run_below, run_memb = 0.0, 0.0
                hist.append({"step": step, "loss": ml, "aux": run_aux / run_n, "lr": lr})
                run_loss, run_aux, run_n, wait, tl = 0.0, 0.0, 0, 0.0, time.time()
            if SAVE_EPOCHS and step % spe == 0:
                torch.save({"state": model.state_dict(), "opts": [o.state_dict() for o in opts], "step": START[0] + step, "config": cfg,
                            "mean": mean.cpu(), "std": std.cpu()}, out / f"ckpt_e{step // spe}.pt")
            if EVAL_EPOCHS and step % spe == 0 and step < total:
                te_ = time.time()
                ev = {"val": float(ndcg_of(va, np.arange(len(va)), predict(model, va, np.arange(len(va)), prep, dom_ev(va)))[3].mean())}
                if len(ho_ids):
                    ev["holdout"] = float(ndcg_of(tr, ho_ids, predict(model, tr, ho_ids, prep, dom_tr))[3].mean())
                if tv_ids is not None:
                    ev["tval"] = float(ndcg_of(tr, tv_ids, predict(model, tr, tv_ids, prep, dom_tr))[3].mean())
                msg = f"эпоха {step // spe}: " + "  ".join(f"{k} {v:.5f}" for k, v in ev.items())
                log(msg + f"  ({time.time() - te_:.0f} с)")
                hist.append({"step": step, "epoch_eval": msg, **ev})
                tl = time.time()
        sec_fit = time.time() - t0
        stop.set()

    # ---------------------------------------------------------------- итог
    if not infer:
        torch.save({"state": model.state_dict(), "config": cfg, "dense": DENSE, "mean": mean.cpu(), "std": std.cpu()}, out / "model.pt")
    res = {"infer": True} if infer else {}
    va_ids = np.arange(len(va))
    if EMA > 0:
        raw = float(ndcg_of(va, va_ids, predict(model, va, va_ids, prep, dom_ev(va)))[3].mean())
        log(f"val NDCG без усреднения весов {raw:.5f}; дальше — веса EMA {EMA}")
        res["ndcg_val_raw"] = raw
        model.load_state_dict(ema)
    sv = predict(model, va, va_ids, prep, dom_ev(va))
    fv, it, yv, nd = ndcg_of(va, va_ids, sv)
    vday = D.val_days(va)
    res |= {"ndcg_val": float(nd.mean()), **{f"ndcg_{d}": float(nd[vday == d].mean()) for d in (22, 24)},
            "gauc_val": auc_per_feed(fv, sv.astype(np.float64), yv)}
    pl.DataFrame({"feed_id": fv.astype(np.int32), "item_id": it.astype(np.int32), "score": sv}).write_parquet(out / "val_pred.parquet")
    if len(ho_ids):
        sh = predict(model, tr, ho_ids, prep, dom_tr)
        fh, ih, yh, ndh = ndcg_of(tr, ho_ids, sh)
        res["ndcg_holdout"] = float(ndh.mean())
        pl.DataFrame({"feed_id": fh.astype(np.int32), "item_id": ih.astype(np.int32), "score": sh,
                      "target": yh.astype(np.int8)}).write_parquet(out / "holdout_pred.parquet")
    if tv_ids is not None:
        st = predict(model, tr, tv_ids, prep, dom_tr)
        ft, itt, yt, ndt = ndcg_of(tr, tv_ids, st)
        res |= {"ndcg_tval": float(ndt.mean()), **{f"ndcg_t{d}": float(ndt[dom[tv_ids] == d].mean()) for d in TVAL_DAYS},
                "gauc_tval": auc_per_feed(ft, st.astype(np.float64), yt), "tval_feeds": int(len(tv_ids))}
        pl.DataFrame({"feed_id": ft.astype(np.int32), "item_id": itt.astype(np.int32), "score": st,
                      "target": yt.astype(np.int8)}).write_parquet(out / "tval_pred.parquet")
    if te is not None:
        ti = np.arange(len(te))
        s_te = predict(model, te, ti, prep, dom_ev(te))
        f_te, i_te, _ = te.flat_meta(ti)
        pl.DataFrame({"feed_id": f_te.astype(np.int32), "item_id": i_te.astype(np.int32), "score": s_te}).write_parquet(out / "test_pred.parquet")
    res |= {"sec_fit": round(sec_fit), "sec": round(time.time() - t0), "gpu_peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1),
            "steps": step, "loss_first": first_loss, "loss_last": hist[-1].get("loss") if hist else None}
    result = {"datetime": time.strftime("%Y-%m-%d %H:%M"), "run": name, **res, "train_feeds": int(len(tr_ids)), "params": n_par,
              "config": cfg, "history": hist}
    (out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    if RESULTS_TSV:
        keys = ("DATASET", "WIDTH", "LAYERS", "EPOCHS", "OPT", "LR", "MAX_FEEDS", "MAX_CAND", "DENSE", "TVAL_DAYS", "SEED", "RETRIEVAL",
                "CAND_ATTN", "COS_BIAS", "GATES", "AUX_HEAD", "DOMAIN", "DOM_LIN", "RANDOM_SHARE", "TRAIN_FEEDS_LIMIT", "INIT", "COOL", "TEACHER", "PACK_TAG", "TRAIN_BACK", "VAL_FIT")
        tsv_row(HERE / RESULTS_TSV, {k: v for k, v in result.items() if k not in ("config", "history")}
                | {k: (",".join(map(str, cfg[k])) if isinstance(cfg[k], (list, tuple)) else cfg[k]) for k in keys})
    if tv_ids is not None:
        log(f"tval NDCG {res['ndcg_tval']:.5f}  (" + ", ".join(f"{d}.09: {res[f'ndcg_t{d}']:.5f}" for d in TVAL_DAYS) + f")  лент {len(tv_ids):,}")
    log(f"val NDCG {res['ndcg_val']:.5f}  (22.09: {res['ndcg_22']:.5f}, 24.09: {res['ndcg_24']:.5f})  GAUC {res['gauc_val']:.4f}"
        + (f"  holdout {res['ndcg_holdout']:.5f}" if "ndcg_holdout" in res else ""))
    log(f"время: обучение {res['sec_fit']} с, всего {res['sec']} с; пик GPU {res['gpu_peak_gb']} ГБ; результат {out / 'result.json'}")
    print("RESULT_JSON:" + json.dumps({k: v for k, v in result.items() if k not in ("config", "history")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
