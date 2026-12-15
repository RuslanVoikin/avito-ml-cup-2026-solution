#! /usr/bin/env python3
"""Поведенческие векторы объявлений (item2vec по историям лент train) «с отставанием», выровненные по строкам кэшей стенда.

Зачем: совместные появления «кандидат ↔ события истории» (`build_cooc_lag.py`) — самая сильная табличная группа ранкера,
но связи есть у 15–17% строк val / test. Векторы, обученные на тех же последовательностях, обобщают связи транзитивно.
Чтобы плотность у train и у val / test совпадала, таблица векторов ленты отстаёт от неё так же, как таблицы `lag12c`:
- val / test: таблица по историям всех лент train (дни ≤ 19); истории лент val / test в корпус не входят;
- лента train дня d с окном «назад» (`lg_fwd` = 0 в `data/cache/H3F/lg12_<кэш>.npy`): таблица по лентам train дней
  ≤ e = d − расстояние (`lg_lag`·10) — то же правило `table(S, 0, e)`, что в `build_cooc_lag.py`;
- лента train с окном «вперёд» и ленты без окна: векторы нулевые (последовательность своего пользователя из векторов
  не вычесть, а его поздние истории выдают клик); модель отличает такие ленты по флагу `lg_fwd`.

Корпус таблицы e: по пользователю — истории его лент дней ≤ e, склеенные от поздней к ранней, повтор объявления один раз
(та же последовательность, что у таблицы совместных появлений, `E213_cooc.compact`). Словарь таблицы — объявления,
встретившиеся в её корпусе у MINC = 3 и более пользователей. Модель — SGNS на GPU (torch, разреженные обновления, градиенты
вручную, простой SGD), одна общая таблица входа и выхода (TIED): cos двух векторов прямо приближает PMI совместного
появления, и один вектор годится и кандидату, и событию истории. Таблицы учатся цепочкой по возрастанию e (7, 8, …, 14, 19)
с тёплым стартом от предыдущей и полным проходом по корпусу ≤ e: пространства таблиц согласованы (команда `train` печатает
средний косинус вектора одного объявления между соседними таблицами, `check` — между всеми парами).

Редкие объявления (в корпусе e есть, но меньше чем у MINC пользователей; с MINC = 1 таблица не влезает в 6 ГБ карты):
команда `fold` даёт им «свёрнутый» вектор — нормированную сумму векторов соседей по последовательностям из таблицы e.
Выкладка с IV_FOLD=1 пишет вариант `ivf_*`: вектор из таблицы, а где его нет — свёрнутый. Покрытие кандидатов val
0.42 -> 0.59, AUC скора «макс. косинус с историей» 0.550 -> 0.561.

Файлы (`data/cache/IV/`):
  vocab.npy                     item_id словаря (по возрастанию), [V]
  tab_e<e>.npy                  int8 [V, DIMV]: нормированный вектор ×127; нулевая строка — объявления нет в таблице e
  fold_e<e>_items.npy, fold_e<e>.npy   свёрнутые векторы редких объявлений: item_id (по возрастанию) и int8 [n, DIMV]
  hitem_<кэш>.npy               item_id событий истории кэша (в порядке hidx.npy), int32 [сумма hlen]
  iv_c_<кэш>.npy, ivf_c_<кэш>.npy   int8 [строк кандидатов, DIMV] — вектор кандидата из таблицы его ленты (нули — нет)
  iv_h_<кэш>.npy, ivf_h_<кэш>.npy   int8 [событий истории, DIMV] — то же для событий истории
  iv_meta.json, ivf_meta.json   DIMV, настройки, время, согласованность соседних таблиц, покрытия
  iv_check.json, ivf_check.json покрытия по дням / глубине окна и AUC внутри ленты (проверки отчёта notes/iv_2026-11-28.md)

Запуск (`train` и `tune` — на GPU, пик карты 5.3 ГБ):
  python trank/build_iv.py hist BM_train b1_val b1_test       # item_id событий истории кэшей + сверка выравнивания, 3 мин
  python trank/build_iv.py train        # цепочка таблиц, GPU, 40 мин
  python trank/build_iv.py fold                               # свёрнутые векторы редких объявлений, CPU, 5 мин
  python trank/build_iv.py export BM_train b1_val b1_test     # iv_c_*, iv_h_*; с IV_FOLD=1 — ivf_c_*, ivf_h_*; 3 мин
  python trank/build_iv.py check                              # покрытия и AUC -> iv_check.json (IV_FOLD=1 — ivf_check.json)
Весь train (таблицы те же, GPU не нужна; файлы 7.9 и 18.7 ГБ на вариант):
  python trank/build_iv.py hist b1_full_train && IV_FOLD=1 python trank/build_iv.py export b1_full_train
Подбор настроек (внутренняя метрика без меток val, см. cmd_tune): python trank/build_iv.py tune имя:ключ=значение,…
Настройки — переменные окружения IV_* (ниже); IV_DIR — другой каталог таблиц и выкладки, IV_RESUME=1 — продолжить цепочку.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from numba import njit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nextrec_bench"))
from build_cooc_lag import sequences, spans, table  # noqa: E402
from build_pack_lag import H3, OUT as HEUR, SPL, R, feed_days, say  # noqa: E402

HIT = f"{R}/data/cache/IV"                  # item_id событий истории кэшей (от таблиц не зависят)
IV = os.environ.get("IV_DIR", HIT)          # таблицы и выкладка; IV_DIR — другой каталог для пробной цепочки
GRP, PACK = "lg12", "packlag12c"
HIST_SRC = {"train": f"{R}/data/cache/E236/tr_lists_all.parquet", "val": f"{R}/data/cache/E213/val_lists.parquet",
            "test": f"{R}/data/cache/E213/test_lists.parquet"}
LAST = 19                                   # последний день train: таблица val / test
ENV = lambda k, v: type(v)(os.environ.get(k, v))  # noqa: E731
DIMV = ENV("IV_DIM", 32)
MINC = ENV("IV_MINC", 3)                    # объявление в словаре таблицы: встретилось у MINC и более пользователей
WINDOW = ENV("IV_WINDOW", 10)               # окно (динамическое, как в word2vec: 1..WINDOW на центр)
NEG = ENV("IV_NEG", 5)                      # негативов на пару, по частоте^0.75
TIED = ENV("IV_TIED", 1)                    # одна таблица на вход и выход
EP0, EP1 = ENV("IV_EP0", 12), ENV("IV_EP1", 4)          # эпох: первая таблица цепочки / каждая следующая
ADAGRAD = ENV("IV_ADAGRAD", 0)              # 1 — построчный Adagrad (на внутренней метрике хуже простого SGD: 0.564 против 0.579)
# шаг: начало первой таблицы / следующих, конец. LR1 = 0.05 расшатывает таблицу на каждом звене (косинус соседних 0.88),
# 0.02 — 0.95 при той же внутренней метрике, 0.01 — 0.97, метрика чуть ниже
LR0, LR1, LR_END = ENV("IV_LR0", 0.05), ENV("IV_LR1", 0.02), ENV("IV_LR_END", 0.002)
BATCH, CHUNK_PAIRS = 1 << 18, 8_000_000     # пар в шаге; пар в куске корпуса, который лежит на карте
GPU_CAP_GB = 5.8
FOLD = ENV("IV_FOLD", 0)                    # выкладка: редким объявлениям (меньше MINC пользователей) — свёрнутые векторы (команда fold)
PRE = "ivf" if FOLD else "iv"               # имена файлов выкладки: iv_c_* / ivf_c_*


# ---------------------------------------------------------------- корпус

@njit(nogil=True)
def dedup(start, length, item, stamp):
    """Куски последовательностей пользователей без повторов объявления (остаётся первое = самое новое событие)."""
    out = np.empty(length.sum(), np.int32)
    ln = np.zeros(len(length), np.int32)
    n = 0
    for s in range(len(length)):
        n0 = n
        for j in range(start[s], start[s] + length[s]):
            it = item[j]
            if it <= 0 or stamp[it] == s + 1:
                continue
            stamp[it] = s + 1
            out[n] = it
            n += 1
        ln[s] = n - n0
    return out[:n].copy(), ln


def raw_corpus(S, e):
    """Корпус таблицы e: item_id событий и длины последовательностей (ленты train дней ≤ e)."""
    st, ln = table(S, 0, e)
    return dedup(st, ln, S.item, np.zeros(S.mid, np.int32))


def make_vocab(S, e, minc):
    """Словарь: объявления корпуса e, встретившиеся у minc и более пользователей; kid: item_id -> номер или −1."""
    it, _ = raw_corpus(S, e)
    cnt = np.bincount(it, minlength=S.mid)
    vocab = np.flatnonzero(cnt >= minc).astype(np.int32)
    kid = np.full(S.mid, -1, np.int32)
    kid[vocab] = np.arange(len(vocab), dtype=np.int32)
    return vocab, kid


def corpus(S, e, kid, V, minc):
    """Токены (номера словаря) и номера последовательностей корпуса e; cnt — число пользователей объявления в корпусе e,
    active — объявление входит в таблицу e (cnt ≥ minc). Объявления вне таблицы из последовательностей выброшены."""
    it, sl = raw_corpus(S, e)
    n_raw = len(it)
    tok = kid[it]
    del it
    cnt = np.bincount(tok[tok >= 0], minlength=V)
    active = cnt >= minc
    keep = tok >= 0
    keep[keep] = active[tok[keep]]
    sid = np.repeat(np.arange(len(sl), dtype=np.int32), sl)[keep]
    return tok[keep], sid, cnt, active, n_raw


# ---------------------------------------------------------------- SGNS на GPU

def gpu():
    import torch
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(GPU_CAP_GB * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    return torch, dev


def init_tables(torch, dev, V, dim, tied, seed=0):
    """Таблицы входа и выхода (при tied — один тензор) и построчные накопители Adagrad (None — простой SGD)."""
    g = torch.Generator(device=dev).manual_seed(seed)
    W = torch.rand((V, dim), device=dev, generator=g).sub_(0.5).div_(dim)   # на месте: копия таблицы не влезает в предел карты
    G = torch.zeros(V, device=dev) if ADAGRAD else None
    if tied:
        return W, W, G, G
    return W, torch.zeros((V, dim), device=dev), G, (torch.zeros(V, device=dev) if ADAGRAD else None)


def update(Wt, Gt, idx, grad, lr):
    """Разреженный шаг: SGD или построчный Adagrad (накопитель — средний квадрат градиента строки)."""
    if Gt is None:
        Wt.index_add_(0, idx, grad, alpha=-lr)
    else:
        Gt.index_add_(0, idx, grad.pow(2).mean(1))
        Wt.index_add_(0, idx, grad * (-lr / (Gt[idx] + 1e-10).sqrt())[:, None])


def train_stage(torch, dev, W, Wo, G, Go, tok, sid, cnt, active, epochs, lr0, lr1, window=None, neg=None, seed=0, tag=""):
    """SGNS по корпусу (tok, sid): epochs проходов, шаг линейно lr0 -> lr1. W — таблица входа, Wo — выхода (тот же тензор,
    если таблица общая). Корпус лежит в памяти, на карту идёт кусками подряд (порядок кусков и пар внутри куска случаен)."""
    window, neg = window or WINDOW, neg or NEG
    N, t0 = len(tok), time.time()
    cdf = torch.cumsum(torch.from_numpy((cnt * active).astype(np.float64) ** 0.75).to(dev), 0)
    cdf /= cdf[-1].clone()
    ch = CHUNK_PAIRS // (window + 1)
    starts = np.arange(0, N, ch)
    rng = np.random.default_rng(seed)
    g = torch.Generator(device=dev).manual_seed(seed)
    done, total = 0, epochs * N
    with torch.no_grad():
        for ep in range(epochs):
            loss_sum = pairs = 0.0
            for s in rng.permutation(starts):
                t = torch.from_numpy(tok[s:s + ch]).to(dev).long()
                q = torch.from_numpy(sid[s:s + ch]).to(dev)
                b = torch.randint(1, window + 1, (len(t),), device=dev, generator=g)
                cs, os_ = [], []
                for d in range(1, window + 1):
                    same = q[:-d] == q[d:]
                    m = same & (b[:-d] >= d)
                    cs.append(t[:-d][m]); os_.append(t[d:][m])
                    m = same & (b[d:] >= d)
                    cs.append(t[d:][m]); os_.append(t[:-d][m])
                c, o = torch.cat(cs), torch.cat(os_)
                del cs, os_, t, q, b
                perm = torch.randperm(len(c), device=dev, generator=g)
                nb = max(len(c) // BATCH, 1)
                for i, j in enumerate(perm.chunk(nb)):
                    lr = lr0 + (lr1 - lr0) * min((done + (i / nb) * ch) / total, 1.0)
                    ci, oi = c[j], o[j]
                    ni = torch.searchsorted(cdf, torch.rand((len(j), neg), device=dev, dtype=torch.float64, generator=g)).clamp_max(len(cdf) - 1)
                    u, vo, vn = W[ci], Wo[oi], Wo[ni]
                    sp = (u * vo).sum(-1)
                    sn = torch.bmm(vn, u[:, :, None])[..., 0]
                    gp, gn = torch.sigmoid(sp) - 1, torch.sigmoid(sn)
                    gu = gp[:, None] * vo + torch.bmm(gn[:, None, :], vn)[:, 0]
                    update(W, G, ci, gu, lr)
                    update(Wo, Go, oi, gp[:, None] * u, lr)
                    update(Wo, Go, ni.reshape(-1), (gn[:, :, None] * u[:, None, :]).reshape(-1, u.shape[1]), lr)
                    if i % 8 == 0:
                        loss_sum += float(-(torch.nn.functional.logsigmoid(sp).sum() + torch.nn.functional.logsigmoid(-sn).sum())) / len(j)
                        pairs += 1
                done += ch
                del c, o, perm
            say(f"{tag} эпоха {ep + 1}/{epochs}: loss {loss_sum / max(pairs, 1):.4f}, шаг {lr:.4f}, {time.time() - t0:.0f} с, "
                f"карта пик {torch.cuda.max_memory_allocated() / 2**30:.2f} ГБ")
    return time.time() - t0


def unit(torch, W, active=None):
    """Нормированные векторы на CPU (float32); строки вне таблицы — нули. Кусками: копия таблицы на карту не влезает."""
    X = np.empty(tuple(W.shape), np.float32)
    for s in range(0, len(W), 2_000_000):
        X[s:s + 2_000_000] = torch.nn.functional.normalize(W[s:s + 2_000_000], dim=1).cpu().numpy()
    if active is not None:
        X[~active] = 0
    return X


def cmd_train(args):
    """Цепочка таблиц по возрастанию e с тёплым стартом. IV_RESUME=1 — продолжить с последней готовой таблицы (ckpt.npy)."""
    edges = [int(a) for a in args] or [7, 8, 9, 10, 11, 12, 13, 14, LAST]
    assert edges == sorted(edges)
    torch, dev = gpu()
    os.makedirs(IV, exist_ok=True)
    S = sequences()
    say(f"последовательностей {len(S.ufirst):,}, лент {len(S.day):,}, событий {len(S.item):,}")
    vocab, kid = make_vocab(S, edges[-1], MINC)
    V = len(vocab)
    say(f"словарь (корпус ≤ {edges[-1]}, от {MINC} пользователей): {V:,}")
    W, Wo, G, Go = init_tables(torch, dev, V, DIMV, TIED)
    cfg = {"DIMV": DIMV, "MINC": MINC, "WINDOW": WINDOW, "NEG": NEG, "TIED": TIED, "ADAGRAD": ADAGRAD, "EP0": EP0, "EP1": EP1, "LR0": LR0, "LR1": LR1,
           "LR_END": LR_END, "BATCH": BATCH, "V": V, "edges": edges}
    meta, prev, prev_active = cfg | {"tables": {}}, None, None
    if ENV("IV_RESUME", 0):
        meta = json.load(open(f"{IV}/iv_train.json"))
        assert {k: meta[k] for k in cfg} == cfg and TIED and not ADAGRAD and (np.load(f"{IV}/vocab.npy") == vocab).all(), "настройки не те, что у начатой цепочки"
        ck = np.load(f"{IV}/ckpt.npy", mmap_mode="r")
        for s in range(0, V, 2_000_000):
            W[s:s + 2_000_000] = torch.from_numpy(np.asarray(ck[s:s + 2_000_000])).to(dev)
        prev_active = np.load(f"{IV}/ckpt_active.npy")
        prev = unit(torch, W, prev_active)
        say("продолжение цепочки, готовы таблицы", list(meta["tables"]))
    else:
        np.save(f"{IV}/vocab.npy", vocab)
    for k, e in enumerate(edges):
        if str(e) in meta["tables"]:
            continue
        tok, sid, cnt, active, n_raw = corpus(S, e, kid, V, MINC)
        say(f"таблица ≤ {e}: событий без повторов {n_raw:,}, в словаре таблицы {len(tok):,} ({len(tok) / n_raw:.3f}), объявлений {int(active.sum()):,}")
        sec = train_stage(torch, dev, W, Wo, G, Go, tok, sid, cnt, active, EP1 if k else EP0, LR1 if k else LR0, LR_END, seed=e, tag=f"≤ {e}")
        X = unit(torch, W, active)
        np.save(f"{IV}/tab_e{e}.npy", np.rint(X * 127).astype(np.int8))
        info = {"events_dedup": int(n_raw), "tokens": int(len(tok)), "items": int(active.sum()), "sec": round(sec)}
        if prev is not None:   # согласованность с предыдущей таблицей: косинус вектора одного объявления
            both = np.flatnonzero(prev_active & active)
            cs = np.einsum("ij,ij->i", X[both], prev[both])
            w = cnt[both].astype(np.float64)
            info |= {"cos_prev_mean": float(cs.mean()), "cos_prev_p10": float(np.percentile(cs, 10)), "cos_prev_wmean": float((cs * w).sum() / w.sum()),
                     "items_new": int((active & ~prev_active).sum())}
            say(f"таблица ≤ {e}: косинус с предыдущей таблицей по {len(both):,} общим объявлениям: средний {info['cos_prev_mean']:.3f}, "
                f"10-й перцентиль {info['cos_prev_p10']:.3f}, средний с весом частоты {info['cos_prev_wmean']:.3f}")
        meta["tables"][str(e)] = info
        prev, prev_active = X, active
        del tok, sid
        if e != edges[-1]:   # точка продолжения: сырая таблица и состав предыдущей
            ck = np.lib.format.open_memmap(f"{IV}/ckpt.tmp.npy", "w+", np.float32, (V, DIMV))
            for s in range(0, V, 2_000_000):
                ck[s:s + 2_000_000] = W[s:s + 2_000_000].cpu().numpy()
            ck.flush()
            del ck
            np.save(f"{IV}/ckpt_active.npy", active)
            os.replace(f"{IV}/ckpt.tmp.npy", f"{IV}/ckpt.npy")
        meta["gpu_peak_gb"] = max(meta.get("gpu_peak_gb", 0), round(torch.cuda.max_memory_allocated() / 2**30, 2))
        json.dump(meta, open(f"{IV}/iv_train.json", "w"), indent=1)
    for f in ("ckpt.npy", "ckpt_active.npy"):
        if os.path.exists(f"{IV}/{f}"):
            os.remove(f"{IV}/{f}")
    say("готово; пик карты", meta["gpu_peak_gb"], "ГБ")


def random_feeds(feed):
    """Найденные случайные ленты train: post > 0.5 (как data.train_meta)."""
    import polars as pl
    s = pl.read_parquet(f"{R}/runs/064_random_train/select2.parquet", columns=["feed_id", "post2_A", "post2_B"])
    d = pl.DataFrame({"feed_id": feed}).join(s, on="feed_id", how="left", maintain_order="left")
    return ((d["post2_A"] + d["post2_B"]) / 2).fill_null(0.0).to_numpy() > 0.5


def cmd_tune(args):
    """Внутренняя метрика настроек (метки val не используются): таблица по лентам train дней ≤ 9, AUC внутри ленты скора
    «макс. косинус кандидата с событиями истории» на случайных лентах train дней 12–14 мини-стенда M — отставание 3–5 дней,
    как у val, истории этих лент в корпус не входят. Аргументы: имя:ключ=значение,… (dim, minc, window, neg, tied, ep0, ep1,
    lr0, lr1, chain=7+8+9 — цепочка с тёплым стартом вместо обучения с нуля)."""
    torch, dev = gpu()
    os.makedirs(f"{IV}/log", exist_ok=True)
    S = sequences()
    tag = "BM_train"
    path, split, feed, mlen, hlen, coff, hoff = cache_arrays(tag)
    day = feed_tables(tag)[0]
    fs = np.flatnonzero(random_feeds(feed) & (day >= 12) & (day <= 14))
    rows, hrow = spans(coff, fs), spans(hoff, fs)
    ci, hi = np.asarray(np.load(f"{path}/item.npy", mmap_mode="r")[rows]), np.asarray(np.load(f"{HIT}/hitem_{tag}.npy", mmap_mode="r")[hrow])
    y, g = np.asarray(np.load(f"{path}/target.npy", mmap_mode="r")[rows]), np.repeat(np.arange(len(fs)), mlen[fs])
    say(f"лент для метрики {len(fs):,}, строк {len(rows):,}, событий {len(hrow):,}")
    for a in args:
        name, _, kv = a.partition(":")
        cfg = dict(dim=DIMV, minc=MINC, window=WINDOW, neg=NEG, tied=TIED, ep0=EP0, ep1=EP1, lr0=LR0, lr1=LR1, lr_end=LR_END, chain="9", adagrad=ADAGRAD)
        cfg |= {k: type(cfg[k])(v) for k, v in (x.split("=") for x in kv.split(",") if x)}
        edges = [int(x) for x in cfg["chain"].split("+")]
        globals()["ADAGRAD"] = cfg["adagrad"]
        vocab, kid = make_vocab(S, edges[-1], cfg["minc"])
        W, Wo, G, Go = init_tables(torch, dev, len(vocab), cfg["dim"], cfg["tied"])
        sec, cos_prev = 0, None
        for k, e in enumerate(edges):
            if k:   # согласованность с предыдущей таблицей цепочки
                prev = unit(torch, W, active)
            tok, sid, cnt, active, n_raw = corpus(S, e, kid, len(vocab), cfg["minc"])
            sec += train_stage(torch, dev, W, Wo, G, Go, tok, sid, cnt, active, cfg["ep1"] if k else cfg["ep0"], cfg["lr1"] if k else cfg["lr0"], cfg["lr_end"],
                               window=cfg["window"], neg=cfg["neg"], seed=e, tag=f"{name} ≤ {e}")
            if k:
                both = (prev != 0).any(1) & active
                cos_prev = round(float(np.einsum("ij,ij->i", unit(torch, W, active)[both], prev[both]).mean()), 4)
                del prev
        X = {"in": unit(torch, W, active)}
        if not cfg["tied"]:
            X["out"] = unit(torch, Wo, active)
            X["avg"] = X["in"] + X["out"]

        def vec(T, items):
            j = np.where(items < S.mid, kid[np.minimum(items, S.mid - 1)], -1)
            v = T[np.maximum(j, 0)]
            v[j < 0] = 0
            return v
        r = {"name": name, **cfg, "V": int(active.sum()), "tokens": int(len(tok)), "sec": round(sec), "gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
             "cos_prev": cos_prev}
        for vn, (a_, b_) in {"in": ("in", "in"), "avg": ("avg", "avg"), "c_out": ("out", "in"), "c_in_h_out": ("in", "out")}.items():
            if a_ in X and b_ in X:
                cv, hv = vec(X[a_], ci), vec(X[b_], hi)
                sc = feed_scores(cv, hv, mlen[fs], hlen[fs])
                cov = (sc[:, 0] != 0)
                r |= {f"{vn}_auc_max": round(gauc(y, sc[:, 0], g), 4), f"{vn}_auc_top5": round(gauc(y, sc[:, 1], g), 4),
                      f"{vn}_auc_max@scored": round(gauc(y[cov], sc[cov, 0], g[cov]), 4), "cand_vec": round(float((cv != 0).any(1).mean()), 4),
                      "scored": round(float(cov.mean()), 4)}
        say("TUNE", json.dumps(r, ensure_ascii=False))
        with open(f"{IV}/log/tune.jsonl", "a") as f:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        del W, Wo, G, Go, X, tok, sid
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


@njit(nogil=True)
def fold_acc(it, sl, act, rid, T, window, acc):
    """Сумма векторов соседей (объявления таблицы, в окне, вес (window − d + 1) / window, как у динамического окна) по
    вхождениям редких объявлений: acc[rid] += w · T[сосед]."""
    p0 = 0
    for s in range(len(sl)):
        n = sl[s]
        for i in range(n):
            r = rid[it[p0 + i]]
            if r < 0:
                continue
            for j in range(max(0, i - window), min(n, i + window + 1)):
                k = act[it[p0 + j]]
                if k < 0 or j == i:
                    continue
                w = (window - abs(i - j) + 1) / window
                for d in range(T.shape[1]):
                    acc[r, d] += w * T[k, d]
        p0 += n


def cmd_fold(args):
    """Свёрнутые векторы редких объявлений: объявлению корпуса e, которого нет в таблице e (встретилось меньше чем у MINC
    пользователей), — нормированная сумма векторов его соседей по последовательностям (то, к чему SGNS и так тянет редкое
    объявление первым шагом). Обучения нет, GPU не нужна. Пишет fold_e<e>_items.npy (item_id по возрастанию) и
    fold_e<e>.npy (int8 [n, DIMV]); объявления без соседей из таблицы не пишутся."""
    edges = [int(a) for a in args] or json.load(open(f"{IV}/iv_train.json"))["edges"]
    S = sequences()
    vocab = np.load(f"{IV}/vocab.npy")
    meta = json.load(open(f"{IV}/iv_fold.json")) if os.path.exists(f"{IV}/iv_fold.json") else {}
    for e in edges:
        T = np.load(f"{IV}/tab_e{e}.npy")
        it, sl = raw_corpus(S, e)
        cnt = np.bincount(it, minlength=S.mid)
        act = np.full(S.mid, -1, np.int32)
        ok = (T != 0).any(1)
        act[vocab[ok]] = np.flatnonzero(ok).astype(np.int32)
        rare = np.flatnonzero((cnt > 0) & (act < 0)).astype(np.int32)
        rid = np.full(S.mid, -1, np.int32)
        rid[rare] = np.arange(len(rare), dtype=np.int32)
        acc = np.zeros((len(rare), T.shape[1]), np.float32)
        fold_acc(it, sl, act, rid, T, WINDOW, acc)
        del it, rid, act
        out = np.zeros(acc.shape, np.int8)
        for s in range(0, len(acc), 4_000_000):
            a = acc[s:s + 4_000_000]
            out[s:s + 4_000_000] = np.rint(a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9) * 127).astype(np.int8)
        keep = (out != 0).any(1)
        np.save(f"{IV}/fold_e{e}_items.npy", rare[keep])
        np.save(f"{IV}/fold_e{e}.npy", out[keep])
        meta[str(e)] = {"rare_items": int(len(rare)), "folded": int(keep.sum()), "window": WINDOW}
        say(f"таблица ≤ {e}: редких объявлений {len(rare):,}, со свёрнутым вектором {int(keep.sum()):,}")
        del acc, out, T
        json.dump(meta, open(f"{IV}/iv_fold.json", "w"), indent=1)


# ---------------------------------------------------------------- события истории кэша и выравнивание

def cache_arrays(tag):
    path, split = SPL[tag]
    mlen, hlen = np.load(f"{path}/mlen.npy").astype(np.int64), np.load(f"{path}/hlen.npy").astype(np.int64)
    return path, split, np.load(f"{path}/feed.npy"), mlen, hlen, np.r_[0, np.cumsum(mlen)], np.r_[0, np.cumsum(hlen)]


def cmd_hist(tags):
    """item_id событий истории кэша: сырой список history__item_id ленты кладётся на место её событий в hidx.npy.
    Кэш (E036 / E046_prepare) разворачивает список истории как есть — порядок «0 — самое свежее», до 256 событий, без
    пропусков; сверка: длина списка = hlen, пары (item_id, hidx) взаимно однозначны и согласованы с (item, cidx) кандидатов."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    os.makedirs(HIT, exist_ok=True)
    for tag in tags:
        path, split, feed, mlen, hlen, coff, hoff = cache_arrays(tag)
        pos = np.full(int(feed.max()) + 1, -1, np.int64)
        pos[feed] = np.arange(len(feed))
        out = np.lib.format.open_memmap(f"{HIT}/hitem_{tag}.npy", "w+", np.int32, (int(hoff[-1]),))
        seen, nulls = np.zeros(len(feed), bool), 0
        for b in pq.ParquetFile(HIST_SRC[split]).iter_batches(batch_size=50_000, columns=["feed_id", "history__item_id"]):
            f = b.column(0).to_numpy()
            ok = (f <= feed.max()) & (pos[np.minimum(f, feed.max())] >= 0)
            if not ok.any():
                continue
            col = b.column(1)
            n = pc.list_value_length(col).fill_null(0).to_numpy().astype(np.int64)
            vals = col.flatten()
            nulls += vals.null_count
            vals = vals.fill_null(0).to_numpy()
            assert len(vals) == n.sum()
            off = np.r_[0, np.cumsum(n)]
            p = pos[f[ok]]
            assert (n[ok] == hlen[p]).all(), f"{tag}: длина сырого списка истории не равна hlen"
            out[spans(hoff, p)] = vals[spans(off, np.flatnonzero(ok))]
            seen[p] = True
        assert seen.all(), f"{tag}: не для всех лент кэша нашёлся список истории"
        out.flush()
        # сверка выравнивания: (item_id, hidx) взаимно однозначны; та же таблица, что у кандидатов (item, cidx)
        hidx = np.load(f"{path}/hidx.npy", mmap_mode="r")
        hi, hx = np.asarray(out), np.asarray(hidx)
        m = hx >= 0
        pairs = np.unique((hi[m].astype(np.int64) << 32) | hx[m].astype(np.int64))
        n_item, n_idx = len(np.unique(pairs >> 32)), len(np.unique(pairs & 0xFFFFFFFF))
        ci, cx = np.load(f"{path}/item.npy"), np.load(f"{path}/cidx.npy")
        mc = cx >= 0
        cp = np.unique((ci[mc].astype(np.int64) << 32) | cx[mc].astype(np.int64))
        both = np.unique(np.r_[pairs, cp])
        res = {"events": int(len(hi)), "null_items": int(nulls), "zero_items": int((hi <= 0).sum()), "hidx_missing": float((~m).mean()),
               "pairs": int(len(pairs)), "items": int(n_item), "hidx": int(n_idx),
               "with_cand_pairs": int(len(both)), "with_cand_items": int(len(np.unique(both >> 32))), "with_cand_idx": int(len(np.unique(both & 0xFFFFFFFF)))}
        ok = res["pairs"] == res["items"] == res["hidx"] and res["with_cand_pairs"] == res["with_cand_items"] == res["with_cand_idx"]
        say(tag, "выравнивание событий истории:", "СХОДИТСЯ" if ok else "НЕ СХОДИТСЯ", res)
        json.dump(res | {"ok": bool(ok)}, open(f"{HIT}/hitem_{tag}.json", "w"), indent=1)


# ---------------------------------------------------------------- выкладка по строкам кэша

def feed_tables(tag):
    """Для лент кэша: день, последний день таблицы e (−1 — таблицы нет: окно вперёд или окна нет), расстояние, дней в окне."""
    path, split, feed, mlen, hlen, coff, hoff = cache_arrays(tag)
    _, day = feed_days(path, split)
    G = np.asarray(np.load(f"{H3}/{GRP}_{tag}.npy", mmap_mode="r")[coff[:-1]])
    dist, fwd, has = np.rint(G[:, 0] * 10).astype(np.int64), G[:, 1] > 0.5, G[:, 2] > 0
    if split == "train":
        edge = np.where(has & ~fwd, day - dist, -1)
        assert (dist[edge >= 0] >= 3).all(), "таблица ленты train ближе 3 дней к ленте"
    else:
        assert not fwd.any() and has.all() and (day - dist == LAST).all()
        edge = np.full(len(feed), LAST, np.int64)
    return day, edge, dist, np.rint(G[:, 2] * 12).astype(np.int64)


def lookup(tabs, items, out, rows, step=4_000_000):
    """out[rows] = вектор items из первой таблицы tabs = [(item_id по возрастанию, int8 [n, D]), …], где он не нулевой;
    нет нигде — нули. rows — по возрастанию. Возвращает число строк с вектором."""
    nz = 0
    for s in range(0, len(rows), step):
        r = rows[s:s + step]
        it = np.asarray(items[r])
        v = np.zeros((len(r), out.shape[1]), np.int8)
        for ids, T in tabs:
            j = np.searchsorted(ids, it).clip(0, len(ids) - 1)
            ok = (ids[j] == it) & ~(v != 0).any(1)
            v[ok] = T[j[ok]]
        out[r] = v
        nz += int((v != 0).any(1).sum())
    return nz


def cmd_export(tags):
    vocab = np.load(f"{IV}/vocab.npy")
    dim = np.load(f"{IV}/tab_e{LAST}.npy", mmap_mode="r").shape[1]
    meta = json.load(open(f"{IV}/{PRE}_meta.json")) if os.path.exists(f"{IV}/{PRE}_meta.json") else {}
    meta |= json.load(open(f"{IV}/iv_train.json")) | {"FOLD": FOLD}
    if FOLD:
        meta["fold"] = json.load(open(f"{IV}/iv_fold.json"))
    meta.setdefault("coverage", {})
    for tag in tags:
        path, split, feed, mlen, hlen, coff, hoff = cache_arrays(tag)
        day, edge, dist, depth = feed_tables(tag)
        item = np.load(f"{path}/item.npy", mmap_mode="r")
        hitem = np.load(f"{HIT}/hitem_{tag}.npy", mmap_mode="r")
        assert len(hitem) == hoff[-1]
        C = np.lib.format.open_memmap(f"{IV}/{PRE}_c_{tag}.npy", "w+", np.int8, (int(coff[-1]), dim))
        Hh = np.lib.format.open_memmap(f"{IV}/{PRE}_h_{tag}.npy", "w+", np.int8, (int(hoff[-1]), dim))
        nz = np.zeros(4, np.int64)   # строк кандидатов с вектором, строк у лент с таблицей, событий с вектором, событий у лент с таблицей
        for e in np.unique(edge[edge >= 0]):
            tabs = [(vocab, np.load(f"{IV}/tab_e{e}.npy"))]
            if FOLD:
                tabs.append((np.load(f"{IV}/fold_e{e}_items.npy"), np.load(f"{IV}/fold_e{e}.npy")))
            fs = np.flatnonzero(edge == e)
            rows, hrow = spans(coff, fs), spans(hoff, fs)
            a, b = lookup(tabs, item, C, rows), lookup(tabs, hitem, Hh, hrow)
            nz += (a, len(rows), b, len(hrow))
            say(tag, f"таблица ≤ {e}: лент {len(fs):,}, кандидатов с вектором {a / max(len(rows), 1):.3f}, событий истории с вектором {b / max(len(hrow), 1):.3f}")
            del tabs
        C.flush(); Hh.flush()
        meta["coverage"][tag] = {"feeds": int(len(feed)), "feeds_with_table": int((edge >= 0).sum()), "cand_rows": int(coff[-1]), "hist_events": int(hoff[-1]),
                                 "cand_nonzero_all": float(nz[0] / coff[-1]), "cand_nonzero_table_feeds": float(nz[0] / max(nz[1], 1)),
                                 "hist_nonzero_all": float(nz[2] / max(hoff[-1], 1)), "hist_nonzero_table_feeds": float(nz[2] / max(nz[3], 1))}
        say(tag, meta["coverage"][tag])
        json.dump(meta, open(f"{IV}/{PRE}_meta.json", "w"), indent=1)


# ---------------------------------------------------------------- проверки

def gauc(y, s, g):
    """AUC внутри ленты (средние ранги ничьих), вес ленты — число строк; ленты с одним классом пропускаются. g — по возрастанию."""
    y, s = np.asarray(y) > 0, np.asarray(s, np.float64)
    o = np.lexsort((s, g))
    gs, ps, pos = g[o], s[o], y[o]
    n, i = len(gs), np.arange(len(gs))
    g_new = np.r_[True, gs[1:] != gs[:-1]]
    run_new = g_new | np.r_[True, ps[1:] != ps[:-1]]
    gid, rid = np.cumsum(g_new) - 1, np.cumsum(run_new) - 1
    run_start = i[run_new]
    rank = run_start[rid] - i[g_new][gid] + (np.diff(np.r_[run_start, n])[rid] + 1) / 2
    cnt, npos = np.bincount(gid).astype(np.float64), np.bincount(gid, pos.astype(np.float64))
    ok = (npos > 0) & (cnt - npos > 0)
    if not ok.any():
        return float("nan")
    auc = (np.bincount(gid, rank * pos)[ok] - npos[ok] * (npos[ok] + 1) / 2) / (npos[ok] * (cnt - npos)[ok])
    return float((auc * cnt[ok]).sum() / cnt[ok].sum())


def feed_scores(cv, hv, mlen, hlen, bs=128):
    """Макс. косинус и среднее top-5 косинусов вектора кандидата с векторами событий истории ленты. cv [строк, D] и
    hv [событий, D] — строки выбранных лент подряд; нулевая строка = вектора нет. 0, если нет вектора кандидата или истории."""
    import torch
    torch.set_num_threads(8)
    F = torch.nn.functional
    coff, hoff = np.r_[0, np.cumsum(mlen)], np.r_[0, np.cumsum(hlen)]
    out = np.zeros((len(cv), 2), np.float32)
    for s in range(0, len(mlen), bs):
        e = min(s + bs, len(mlen))
        ml, hl = torch.from_numpy(mlen[s:e]), torch.from_numpy(hlen[s:e])
        cm, hm = torch.arange(int(ml.max()))[None] < ml[:, None], torch.arange(max(int(hl.max()), 1))[None] < hl[:, None]
        C, Hh = torch.zeros((*cm.shape, cv.shape[1])), torch.zeros((*hm.shape, cv.shape[1]))
        C[cm] = torch.from_numpy(np.asarray(cv[coff[s]:coff[e]], np.float32))
        Hh[hm] = torch.from_numpy(np.asarray(hv[hoff[s]:hoff[e]], np.float32))
        valid = (Hh.abs().sum(-1) > 0)[:, None, :] & (C.abs().sum(-1) > 0)[:, :, None]
        cos = (F.normalize(C, dim=-1) @ F.normalize(Hh, dim=-1).transpose(1, 2)).masked_fill(~valid, -2.0)
        top = cos.topk(min(5, cos.shape[-1]), -1).values
        ok = top > -1.5
        res = torch.stack([torch.where(ok[..., 0], top[..., 0], torch.zeros(())), (top * ok).sum(-1) / ok.sum(-1).clamp_min(1)], -1)
        out[coff[s]:coff[e]] = res[cm].numpy()
    return out


def content_vectors(path, rows, hrow):
    E = np.load(f"{path}/emb.npy", mmap_mode="r")
    ci, hi = np.asarray(np.load(f"{path}/cidx.npy", mmap_mode="r")[rows]), np.asarray(np.load(f"{path}/hidx.npy", mmap_mode="r")[hrow])

    def take(idx):
        u, inv = np.unique(np.maximum(idx, 0), return_inverse=True)
        v = np.asarray(E[u])[inv]
        v[idx < 0] = 0
        return v
    return take(ci), take(hi)


def signal(tag, fs, label=""):
    """AUC внутри ленты для лент fs кэша: скоры векторов, совместные появления all_csum, контентный косинус."""
    path, split, feed, mlen, hlen, coff, hoff = cache_arrays(tag)
    rows, hrow = spans(coff, fs), spans(hoff, fs)
    ml, hl = mlen[fs], hlen[fs]
    y = np.asarray(np.load(f"{path}/target.npy", mmap_mode="r")[rows])
    g = np.repeat(np.arange(len(fs)), ml)
    cv, hv = np.asarray(np.load(f"{IV}/{PRE}_c_{tag}.npy", mmap_mode="r")[rows]), np.asarray(np.load(f"{IV}/{PRE}_h_{tag}.npy", mmap_mode="r")[hrow])
    sc = feed_scores(cv, hv, ml, hl)
    P = np.asarray(np.load(f"{HEUR}/{PACK}_{tag}.npy", mmap_mode="r")[rows][:, [1, 3]])
    ce, he = content_vectors(path, rows, hrow)
    cs = feed_scores(ce, he, ml, hl)[:, 0]
    has_c = (cv != 0).any(1)
    has_h = np.repeat(np.add.reduceat(np.r_[(hv != 0).any(1), False].astype(np.int64), np.r_[0, np.cumsum(hl)[:-1]]) * (hl > 0) > 0, ml)
    cov, nol = has_c & has_h, P[:, 1] == 0
    A = lambda s, m=None: round(gauc(y, s, g) if m is None else gauc(y[m], s[m], g[m]), 4)  # noqa: E731
    r = {"feeds": int(len(fs)), "rows": int(len(rows)), "ctr": round(float((y > 0).mean()), 4),
         "cand_vec": round(float(has_c.mean()), 4), "scored": round(float(cov.mean()), 4), "links": round(float((~nol).mean()), 4),
         "scored_no_links": round(float((cov & nol).mean()), 4),
         "auc_iv_max": A(sc[:, 0]), "auc_iv_top5": A(sc[:, 1]), "auc_csum": A(P[:, 0]), "auc_content_max": A(cs),
         "auc_iv_max@no_links": A(sc[:, 0], nol), "auc_iv_top5@no_links": A(sc[:, 1], nol), "auc_content_max@no_links": A(cs, nol),
         "auc_iv_max@scored": A(sc[:, 0], cov), "auc_iv_top5@scored": A(sc[:, 1], cov), "auc_csum@scored": A(P[:, 0], cov), "auc_content_max@scored": A(cs, cov),
         "auc_iv_max@scored_no_links": A(sc[:, 0], cov & nol), "auc_content_max@scored_no_links": A(cs, cov & nol),
         "auc_iv_max@links": A(sc[:, 0], ~nol), "auc_csum@links": A(P[:, 0], ~nol)}
    if FOLD:   # строки, которым вектор кандидата дала только свёртка редких объявлений
        new = has_c & ~(np.asarray(np.load(f"{IV}/iv_c_{tag}.npy", mmap_mode="r")[rows]) != 0).any(1)
        r |= {"cand_vec_fold_only": round(float(new.mean()), 4), "auc_iv_max@fold_only": A(sc[:, 0], new & cov), "auc_content_max@fold_only": A(cs, new & cov),
              "auc_iv_max@fold_only_no_links": A(sc[:, 0], new & cov & nol)}
    say(label or tag, r)
    return r


def coverage(tag, groups):
    """Доля строк кандидатов и событий истории с ненулевым вектором по группам лент {имя: номера лент}."""
    path, split, feed, mlen, hlen, coff, hoff = cache_arrays(tag)
    C, Hh = np.load(f"{IV}/{PRE}_c_{tag}.npy", mmap_mode="r"), np.load(f"{IV}/{PRE}_h_{tag}.npy", mmap_mode="r")
    cz = np.concatenate([(np.asarray(C[s:s + 8_000_000]) != 0).any(1) for s in range(0, len(C), 8_000_000)])
    hz = np.concatenate([(np.asarray(Hh[s:s + 8_000_000]) != 0).any(1) for s in range(0, len(Hh), 8_000_000)])
    cf = np.add.reduceat(cz.astype(np.int64), coff[:-1])
    hf = np.where(hlen > 0, np.add.reduceat(np.r_[hz, False].astype(np.int64), np.minimum(hoff[:-1], len(hz))), 0)
    P = np.load(f"{HEUR}/{PACK}_{tag}.npy", mmap_mode="r")
    lk = np.concatenate([np.asarray(P[s:s + 8_000_000, 3]) > 0 for s in range(0, len(P), 8_000_000)])
    lf = np.add.reduceat(lk.astype(np.int64), coff[:-1])
    out = {}
    for name, fs in groups.items():
        if len(fs):
            out[name] = {"feeds": int(len(fs)), "cand": round(float(cf[fs].sum() / mlen[fs].sum()), 4), "hist": round(float(hf[fs].sum() / max(hlen[fs].sum(), 1)), 4),
                         "links": round(float(lf[fs].sum() / mlen[fs].sum()), 4)}
    return out


def consistency(n=300_000):
    """Средний косинус вектора одного объявления между таблицами (по объявлениям самой ранней таблицы)."""
    edges = json.load(open(f"{IV}/iv_train.json"))["edges"]
    T = {e: np.load(f"{IV}/tab_e{e}.npy", mmap_mode="r") for e in edges}
    ok = np.flatnonzero((np.asarray(T[edges[0]]) != 0).any(1))
    ix = np.sort(np.random.default_rng(0).choice(ok, min(n, len(ok)), replace=False))
    X = {e: np.asarray(T[e][ix]).astype(np.float32) for e in edges}
    X = {e: x / np.linalg.norm(x, axis=1, keepdims=True) for e, x in X.items()}
    return {f"{a}-{b}": round(float((X[a] * X[b]).sum(1).mean()), 3) for i, a in enumerate(edges) for b in edges[i + 1:]}


def cmd_check(_):
    import polars as pl
    res = {"consistency": consistency(), "coverage": {}, "signal": {}}
    say("согласованность таблиц:", res["consistency"])
    # train
    tag = "BM_train"
    path, split, feed, mlen, hlen, coff, hoff = cache_arrays(tag)
    day, edge, dist, depth = feed_tables(tag)
    rnd = random_feeds(feed)
    back = edge >= 0
    G = {}
    for dd in np.unique(day[back]):
        G[f"train назад, случайные, день {dd}"] = np.flatnonzero(back & rnd & (day == dd))
    for dd in np.unique(day[back]):
        G[f"train назад, все, день {dd}"] = np.flatnonzero(back & (day == dd))
    G["train назад, случайные, все дни"], G["train назад, все, все дни"] = np.flatnonzero(back & rnd), np.flatnonzero(back)
    for k in np.unique(depth[back]):
        G[f"train назад, случайные, дней в окне {k}"] = np.flatnonzero(back & rnd & (depth == k))
    for k in np.unique(dist[back]):
        G[f"train назад, случайные, расстояние {k}"] = np.flatnonzero(back & rnd & (dist == k))
    for k in np.unique(depth[back]):
        for L in np.unique(dist[back & (depth == k)]):
            G[f"train назад, случайные, дней в окне {k}, расстояние {L}"] = np.flatnonzero(back & rnd & (depth == k) & (dist == L))
    G["train вперёд / без окна (нули)"] = np.flatnonzero(~back)
    res["coverage"][tag] = coverage(tag, G)
    S = {"train назад, случайные, дни 12–14": back & rnd & (day >= 12) & (day <= 14), "train назад, случайные, все дни": back & rnd,
         "train назад, случайные, дни 17–19": back & rnd & (day >= 17)}
    for k in np.unique(depth[back]):
        S[f"train назад, случайные, дней в окне {k}"] = back & rnd & (depth == k)
    for name, m in S.items():
        res["signal"][name] = signal(tag, np.flatnonzero(m), name)
    # val / test
    for tag in ("b1_val", "b1_test"):
        path, split, feed, mlen, hlen, coff, hoff = cache_arrays(tag)
        day, edge, dist, depth = feed_tables(tag)
        G = {f"{split} день {dd}": np.flatnonzero(day == dd) for dd in np.unique(day)} | {f"{split} все": np.arange(len(feed))}
        res["coverage"][tag] = coverage(tag, G)
        if split == "val":
            vd = pl.DataFrame({"feed_id": feed}).join(pl.read_parquet(f"{R}/runs/064_random_train/val_day.parquet"), on="feed_id", how="left",
                                                      maintain_order="left")["day"].to_numpy()   # как data.val_days
            assert (vd == day).all()
            for name, m in {"val все": day > 0, "val 22.09": day == 22, "val 24.09": day == 24}.items():
                res["signal"][name] = signal(tag, np.flatnonzero(m), name)
    for tag, c in res["coverage"].items():
        for name, v in c.items():
            print(f"    {name:<60} лент {v['feeds']:>8,}  кандидатов {v['cand']:.3f}  событий {v['hist']:.3f}  связи {v['links']:.3f}", flush=True)
    json.dump(res, open(f"{IV}/{PRE}_check.json", "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    cmd, args = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    {"hist": cmd_hist, "train": cmd_train, "tune": cmd_tune, "fold": cmd_fold, "export": cmd_export, "check": cmd_check}[cmd](args)
