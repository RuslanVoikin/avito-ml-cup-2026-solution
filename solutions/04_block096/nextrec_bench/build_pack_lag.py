#! /usr/bin/env python3
"""Популярность объявления (COEC и число показов) «с отставанием»: у строк train таблица так же стара, как у val и test.

В обычном `pack` (build_pack.py) COEC и it_n строки train считаются по всему train без собственного показа — таблица
включает тот же и будущие дни. Для val и test она отстаёт на 3–10 дней: объявлений без единого показа в train у случайных
лент train 12–14%, на val 31–39%, на test 43–49%. Модель учится на свежей таблице, а применяется на устаревшей.

Здесь таблица каждой ленты — окно до WIN дней train, ближайших к дню ленты на расстоянии не меньше LAG:
- val / test: окно — последние WIN дней train, LAG = день ленты − 19 (22.09: 3, 24.09: 5, test: 7–10);
- train: LAG от 3 до 10 выбирается по хэшу ленты из возможных; окно — дни раньше ленты (как у test), а где ранних дней
  не хватает (лента в первые дни) — дни позже ленты на том же расстоянии.
Счётчики окна приводятся к 12 дням (×12 / число дней окна), формулы COEC и it_n — как в build_pack.py.

Пишет `data/cache/HEUR/packlag<WIN>_<кэш>.npy` — копию pack со столбцами coec, it_n из окна — и группу `h3_lg<WIN>`
(`data/cache/H3F/lg<WIN>_<кэш>.npy`: отставание в днях / 10, окно смотрит вперёд (0 / 1), дней в окне / WIN).
С WIN = 3 без показов в окне остаётся 43% строк val 22.09 и 51% 24.09 (по всем 12 дням — 31% и 39%).

    PACK_WIN=6 python nextrec_bench/build_pack_lag.py [BM_train b1_val b1_test b1_full_train]"""
import json
import os
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import polars as pl

R = str(Path(__file__).resolve().parents[1])
C, OUT, H3 = f"{R}/data/competition", f"{R}/data/cache/HEUR", f"{R}/data/cache/H3F"
Path(OUT).mkdir(parents=True, exist_ok=True)
Path(H3).mkdir(parents=True, exist_ok=True)
WIN = int(os.environ.get("PACK_WIN", 6))     # дней в окне; val / test: последние WIN дней train
TAG, GRP, LAGS, MIN_DAYS = f"lag{WIN}", f"lg{WIN}", tuple(range(3, 11)), 2
TRAIN_DAYS = np.array([6, 7, 8, 9, 10, 11, 12, 13, 14, 17, 18, 19])
SPL = {"BM_train": (f"{R}/data/cache/BM/train", "train"), "b1_val": (f"{R}/data/cache/b1/val", "val"),
       "b1_test": (f"{R}/data/cache/b1/test", "test"), "b1_full_train": (f"{R}/data/cache/b1_full/train", "train")}
DAY = "((timestamp::BIGINT + 10800) // 86400 - 20696)"   # день сентября по Москве, как в data.train_meta
t0 = time.time()


def say(*a):
    print(f"{time.time() - t0:6.0f} с", *a, flush=True)


def item_day():
    """(item, день train) -> показы n, клики c, ожидаемые клики e по кривой позиции; плотные массивы [объявлений, 12]."""
    p = f"{OUT}/itm_day.parquet"
    con = duckdb.connect()
    con.execute("SET threads=12; SET memory_limit='20GB'; SET preserve_insertion_order=false")
    try:
        pl.read_parquet_schema(p)
    except FileNotFoundError:
        con.execute(f"""COPY (WITH pc AS (SELECT p, pos / n AS ctr FROM '{R}/data/cache/portal/pos_curve.parquet'),
            x AS (SELECT {DAY} d, unnest(item_id) item_id, unnest(target) t, unnest(pos) p FROM '{C}/train/impressions/*.parquet')
            SELECT x.item_id, x.d::TINYINT d, count(*)::INTEGER n, sum(t)::FLOAT c, sum(pc.ctr)::FLOAT e FROM x JOIN pc ON pc.p = x.p GROUP BY 1, 2)
            TO '{p}' (FORMAT parquet)""")
    t = pl.read_parquet(p).filter(pl.col("d").is_in(TRAIN_DAYS.tolist()))
    items = np.unique(t["item_id"].to_numpy())
    ii, dd = np.searchsorted(items, t["item_id"].to_numpy()), np.searchsorted(TRAIN_DAYS, t["d"].to_numpy())
    A = np.zeros((3, len(items), len(TRAIN_DAYS)), np.float32)
    for k, col in enumerate(("n", "c", "e")):
        A[k, ii, dd] = t[col].to_numpy()
    say(f"объявлений {len(items):,}, пар (объявление, день) {len(t):,}, показов {A[0].sum():,.0f}, кликов {A[1].sum():,.0f}")
    return items, A


def windows():
    """(день ленты train, LAG) -> (индексы дней окна, вперёд ли); только окна из MIN_DAYS и более дней."""
    W = {}
    for d in TRAIN_DAYS:
        for L in LAGS:
            past = TRAIN_DAYS[TRAIN_DAYS <= d - L][-WIN:]
            fut = TRAIN_DAYS[TRAIN_DAYS >= d + L][:WIN]
            if len(past) >= MIN_DAYS:
                W[(int(d), L)] = (np.searchsorted(TRAIN_DAYS, past), 0, int(d - past[-1]))
            elif len(fut) >= MIN_DAYS:
                W[(int(d), L)] = (np.searchsorted(TRAIN_DAYS, fut), 1, int(fut[0] - d))
    return W


def feed_days(path, split):
    feed = np.load(f"{path}/feed.npy").astype(np.int32)
    src = {"train": f"{R}/data/cache/E236/tr_lists_all.parquet", "val": f"{C}/val/impressions/*.parquet", "test": f"{C}/test/impressions/*.parquet"}[split]
    m = pl.read_parquet(src, columns=["feed_id", "timestamp"]).with_columns(pl.col("feed_id").cast(pl.Int32))
    ts = pl.DataFrame({"feed_id": feed}).join(m, on="feed_id", how="left", maintain_order="left")["timestamp"]
    assert ts.null_count() == 0
    return feed, ((ts.to_numpy().astype(np.int64) + 10800) // 86400 - 20696).astype(np.int64)


def main():
    items, A = item_day()
    W = windows()
    say("окна train (день: LAG→дни окна):", {d: {L: (TRAIN_DAYS[W[(d, L)][0]].tolist(), "вперёд" if W[(d, L)][1] else "назад") for L in LAGS if (d, L) in W}
                                             for d in (6, 10, 14, 17, 19)})
    json.dump(["lg_lag", "lg_fwd", "lg_days"], open(f"{H3}/{GRP}_names.json", "w"))
    for tag, (path, split) in SPL.items():
        if len(sys.argv) > 1 and tag not in sys.argv[1:]:
            continue
        feed, day = feed_days(path, split)
        mlen = np.load(f"{path}/mlen.npy").astype(np.int64)
        coff = np.r_[0, np.cumsum(mlen)]
        item = np.load(f"{path}/item.npy", mmap_mode="r")
        P = np.load(f"{OUT}/pack_{tag}.npy", mmap_mode="r")
        X = np.lib.format.open_memmap(f"{OUT}/pack{TAG}_{tag}.npy", "w+", np.float32, P.shape)
        G = np.lib.format.open_memmap(f"{H3}/{GRP}_{tag}.npy", "w+", np.float32, (P.shape[0], 3))
        # выбор окна ленты
        if split == "train":
            h = (feed.astype(np.int64) * 2654435761 % 2**32) / 2**32
            opts = {int(d): [L for L in LAGS if (int(d), L) in W] for d in np.unique(day)}
            lag = np.array([opts[int(d)][int(u * len(opts[int(d)]))] if opts.get(int(d)) else -1 for d, u in zip(day, h)])
        else:
            lag = day - 19
        stat = {}
        for d in np.unique(day):
            for L in np.unique(lag[day == d]):
                fs = np.flatnonzero((day == d) & (lag == L))
                if split == "train":
                    if (int(d), int(L)) not in W:
                        win, fwd, dist = np.array([], np.int64), 0, 0   # дни вне train (15, 16, 20): таблицы нет
                    else:
                        win, fwd, dist = W[(int(d), int(L))]
                else:
                    win, fwd, dist = np.searchsorted(TRAIN_DAYS, TRAIN_DAYS[-WIN:]), 0, int(L)
                for s in range(0, len(fs), 20_000):
                    f = fs[s:s + 20_000]
                    rows = np.concatenate([np.arange(coff[i], coff[i + 1]) for i in f])
                    rows.sort()
                    it = np.asarray(item[rows])
                    j = np.searchsorted(items, it).clip(0, len(items) - 1)
                    ok = items[j] == it
                    k = len(TRAIN_DAYS) / max(len(win), 1)
                    n, c, e = (np.where(ok, A[q][j][:, win].sum(1), 0.0) * k if len(win) else np.zeros(len(it)) for q in range(3))
                    B = np.array(P[rows])
                    B[:, 12] = (c + 1.0) / (e + 60.0)
                    B[:, 13] = np.log(n + 1.0)
                    X[rows] = B
                    G[rows] = (dist / 10.0, fwd, len(win) / WIN)
                    st = stat.setdefault((int(d), int(L)), [0, 0, 0])
                    st[0] += len(f)
                    st[1] += len(it)
                    st[2] += int((n < 0.5).sum())
        X.flush()
        G.flush()
        say(tag, "день, LAG: лент, доля строк без показов в окне")
        for (d, L), (nf, nr, nz) in sorted(stat.items()):
            print(f"    день {d:>2} LAG {L:>2}: лент {nf:>8,}  без показов {nz / max(nr, 1):.3f}", flush=True)
        byl = {}
        for (d, L), (nf, nr, nz) in stat.items():
            b = byl.setdefault(L, [0, 0, 0])
            b[0] += nf; b[1] += nr; b[2] += nz
        say(tag, "по LAG:", {L: (v[0], round(v[2] / max(v[1], 1), 3)) for L, v in sorted(byl.items())})


if __name__ == "__main__":
    main()
