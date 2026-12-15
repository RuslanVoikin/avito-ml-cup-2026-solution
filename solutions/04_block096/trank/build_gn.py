#! /usr/bin/env python3
"""№ 378: выборка соседей по двудольному графу «пользователь — объявление» для графового блока ранкера (`train.py`, настройка GN).

Граф: рёбра — события историй всех лент train (кэш b1_full/train, 583.6 млн событий, 3.15 млн лент). Сосед кандидата X —
«держатель»: лента другого пользователя, в истории которой лежит X. Для каждой строки кандидатов кэша стенда берутся до K
самых поздних держателей (по одному на пользователя — его самая поздняя подходящая лента), у каждого запоминаются:
строка его ленты в кэше b1_full/train (оттуда сеть берёт его user_embedding), номер события X в его истории (0 — самое
свежее), тип и источник этого события и давность его ленты — дней до границы графа e (не до самой ленты: у test ленты
на 10–11 дней позже границы, у val на 3–5, и давность от ленты разошлась бы с train; расстояние до границы — вход `lg_lag`). Агрегирует соседей сама сеть (блок `Holders` в model.py).

Отставание — то же, что у таблиц `lag12c` и векторов item2vec (`build_iv.feed_tables`), чтобы плотность графа у train и у
val / test совпадала: у val / test граф — все ленты train (дни ≤ 19); у ленты train дня d с окном «назад» — ленты train дней
≤ e = d − расстояние; у лент train с окном «вперёд» и без окна соседей нет. Ленты своего пользователя из соседей исключены.

Файлы (`data/cache/GN/`):
  occ_rank.npy, occ_pos.npy   рёбра графа, отсортированные по (объявление, время ленты): номер ленты по времени, номер события
  items.npy, start.npy        объявления по возрастанию и начало их рёбер в occ_*
  fr_row.npy, fr_uid.npy, fr_day.npy, cut.npy   ленты b1_full/train в порядке времени: строка кэша, пользователь, день; число лент дней ≤ e
  gf_<кэш>.npy   int32 [строк кандидатов, K]     строка ленты держателя в b1_full/train, −1 — нет
  gm_<кэш>.npy   uint8 [строк кандидатов, K, 4]  номер события, тип, источник, дней от ленты держателя до границы графа (до 31)
  gn_<кэш>.npy   int32 [строк кандидатов]        число рёбер объявления в графе ленты (с повторами пользователей)
  meta.json      покрытия

Запуск (CPU; index — 6 мин и до 20 ГБ, export — 2 мин на BM_train):
  python trank/build_iv.py hist b1_full_train       # item_id событий истории всего train (если ещё нет)
  python trank/build_gn.py index
  python trank/build_gn.py export BM_train b1_val b1_test
  python trank/build_gn.py pool b1_val b1_test BM_train     # вторая часть графа: истории других лент того же периода (GN_POOL)
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit, prange

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_iv import HIST_SRC, HIT, LAST, cache_arrays, feed_tables  # noqa: E402
from build_pack_lag import R, say  # noqa: E402

GN = f"{R}/data/cache/GN"
SRC = "b1_full_train"
K = int(os.environ.get("GN_K", 8))
POOL_KEEP = float(os.environ.get("GN_POOL_KEEP", 0.4))   # доля лент пула train (см. pool_edges)
WALK = 64                    # рёбер объявления просматривается не больше (повторы пользователя и свои ленты пропускаются)
RB, PB = 22, 8               # бит на номер ленты по времени и на номер события в ключе сортировки


def feed_meta(path, split):
    """feed_id лент кэша, их время, пользователь и день сентября (как в build_pack_lag.feed_days)."""
    feed = np.load(f"{path}/feed.npy").astype(np.int32)
    m = pl.read_parquet(HIST_SRC[split], columns=["feed_id", "timestamp", "user_id"]).with_columns(pl.col("feed_id").cast(pl.Int32))
    d = pl.DataFrame({"feed_id": feed}).join(m, on="feed_id", how="left", maintain_order="left")
    assert d["timestamp"].null_count() == 0
    ts = d["timestamp"].to_numpy().astype(np.int64)
    return feed, ts, d["user_id"].fill_null(0).to_numpy().astype(np.int64), (ts + 10800) // 86400 - 20696


def cmd_index(_):
    os.makedirs(GN, exist_ok=True)
    path, split, feed, mlen, hlen, coff, hoff = cache_arrays(SRC)
    _, ts, uid, day = feed_meta(path, split)
    F = len(feed)
    assert F < (1 << RB) and hlen.max() <= (1 << PB)
    order = np.lexsort((feed, ts)).astype(np.int32)          # ленты по времени
    rank = np.empty(F, np.int32)
    rank[order] = np.arange(F, dtype=np.int32)
    dr = day[order]
    assert (np.diff(dr) >= 0).all()
    cut = np.array([int((dr <= e).sum()) for e in range(LAST + 1)], np.int64)
    ur = uid[order]
    ur = np.where(ur > 0, ur, -2 - np.arange(F, dtype=np.int64))   # лента без пользователя — сама себе пользователь
    hit = np.load(f"{HIT}/hitem_{SRC}.npy", mmap_mode="r")
    assert len(hit) == hoff[-1]
    key = np.empty(len(hit), np.int64)
    step = 20_000
    for s in range(0, F, step):                                # ключ = объявление | лента по времени | номер события
        e = min(s + step, F)
        a, b = hoff[s], hoff[e]
        it = np.asarray(hit[a:b]).astype(np.int64)
        fi = np.repeat(np.arange(s, e), hlen[s:e])
        key[a:b] = (it << (RB + PB)) | (rank[fi].astype(np.int64) << PB) | (np.arange(a, b) - hoff[fi])
    say(f"рёбер {len(key):,}; сортировка")
    key.sort()
    key = key[np.searchsorted(key, 1 << (RB + PB)):]           # события без объявления (item_id ≤ 0) не нужны
    it = (key >> (RB + PB)).astype(np.int32)
    first = np.flatnonzero(np.r_[True, it[1:] != it[:-1]])
    np.save(f"{GN}/items.npy", it[first])
    np.save(f"{GN}/start.npy", np.r_[first, len(it)].astype(np.int64))
    np.save(f"{GN}/occ_rank.npy", ((key >> PB) & ((1 << RB) - 1)).astype(np.int32))
    np.save(f"{GN}/occ_pos.npy", (key & ((1 << PB) - 1)).astype(np.uint8))
    np.save(f"{GN}/fr_row.npy", order)
    np.save(f"{GN}/fr_uid.npy", ur)
    np.save(f"{GN}/fr_day.npy", dr.astype(np.int32))
    np.save(f"{GN}/cut.npy", cut)
    deg = np.diff(np.r_[first, len(it)])
    say(f"объявлений {len(first):,}; рёбер на объявление: среднее {deg.mean():.1f}, медиана {np.median(deg):.0f}, p99 {np.percentile(deg, 99):.0f}, макс. {deg.max():,}")
    json.dump({"edges": int(len(it)), "items": int(len(first)), "feeds": int(F), "cut": cut.tolist()}, open(f"{GN}/index.json", "w"), indent=1)


@njit(parallel=True, cache=True)
def sample(item, coff, f_uid, f_cut, f_day, items, start, occ_rank, occ_pos, fr_uid, fr_row, fr_day, hoffA, hevA, hsrcA, K, walk, gf, gm, gn):
    for f in prange(len(coff) - 1):
        cr = f_cut[f]
        if cr <= 0:
            continue
        me = f_uid[f]
        us = np.empty(K, np.int64)
        for r in range(coff[f], coff[f + 1]):
            x = item[r]
            j = np.searchsorted(items, x)
            if j >= len(items) or items[j] != x:
                continue
            a, lo, hi = start[j], start[j], start[j + 1]
            while lo < hi:                                     # первое ребро с лентой не раньше границы графа
                mid = (lo + hi) >> 1
                if occ_rank[mid] < cr:
                    lo = mid + 1
                else:
                    hi = mid
            gn[r] = lo - a
            k, i, stop = 0, lo - 1, max(a, lo - walk)
            while i >= stop and k < K:
                g = occ_rank[i]
                uu = fr_uid[g]
                ok = uu != me
                for t in range(k):
                    if us[t] == uu:
                        ok = False
                if ok:
                    us[k] = uu
                    row, p = fr_row[g], occ_pos[i]
                    e = hoffA[row] + p
                    gf[r, k] = row
                    gm[r, k, 0], gm[r, k, 1], gm[r, k, 2] = p, max(hevA[e], 0), max(hsrcA[e], 0)
                    gm[r, k, 3] = min(max(f_day[f] - fr_day[g], 0), 31)
                    k += 1
                i -= 1


def cmd_export(tags):
    L = lambda k: np.load(f"{GN}/{k}.npy")  # noqa: E731
    items, start, occ_rank, occ_pos, fr_uid, fr_row, fr_day, cut = (L(k) for k in ("items", "start", "occ_rank", "occ_pos", "fr_uid", "fr_row", "fr_day", "cut"))
    pA, _, _, _, hlenA, _, hoffA = cache_arrays(SRC)
    hevA, hsrcA = np.load(f"{pA}/hev.npy"), np.load(f"{pA}/hsrc.npy")
    meta = json.load(open(f"{GN}/meta.json")) if os.path.exists(f"{GN}/meta.json") else {}
    for tag in tags:
        path, split, feed, mlen, hlen, coff, hoff = cache_arrays(tag)
        _, ts, uid, day = feed_meta(path, split)
        day2, edge, dist, depth = feed_tables(tag)
        assert (day2 == day).all()
        f_cut = np.where(edge >= 0, cut[np.clip(edge, 0, LAST)], 0).astype(np.int64)
        f_uid = np.where(uid > 0, uid, -1).astype(np.int64)
        n = int(coff[-1])
        gf, gm, gn = np.full((n, K), -1, np.int32), np.zeros((n, K, 4), np.uint8), np.zeros(n, np.int32)
        sample(np.load(f"{path}/item.npy"), coff, f_uid, f_cut, np.maximum(edge, 0).astype(np.int64), items, start, occ_rank, occ_pos, fr_uid, fr_row, fr_day,
               hoffA, hevA, hsrcA, K, WALK, gf, gm, gn)
        np.save(f"{GN}/gf_{tag}.npy", gf)
        np.save(f"{GN}/gm_{tag}.npy", gm)
        np.save(f"{GN}/gn_{tag}.npy", gn)
        tf = np.repeat(edge >= 0, mlen)
        k = (gf >= 0).sum(1)
        res = {"feeds": int(len(feed)), "feeds_with_graph": float((edge >= 0).mean()), "rows": n, "rows_with_holder_all": float((k > 0).mean()),
               "rows_with_holder_graph_feeds": float((k[tf] > 0).mean()), "holders_mean_covered": float(k[k > 0].mean()),
               "rows_full_K": float((k[tf] == K).mean()), "edges_median_covered": float(np.median(gn[k > 0])),
               "gap_days_mean": float(gm[..., 3][gf >= 0].mean()), "pos_median": float(np.median(gm[..., 0][gf >= 0]))}
        if split == "train":                                   # покрытие по глубине графа (дней в окне) — у val / test глубина 12
            dp = np.repeat(depth, mlen)
            res["by_depth"] = {int(d): float((k[tf & (dp == d)] > 0).mean()) for d in np.unique(depth[edge >= 0])}
        meta[tag] = res
        say(tag, json.dumps(res))
        json.dump(meta, open(f"{GN}/meta.json", "w"), indent=1)


# ---------------------------------------------------------------- вторая часть графа: истории «других» того же периода

def pool_edges(kind):
    """Рёбра пула «других лент того же периода», отсортированные по (объявление, время ленты). Пул — тот же, что у эха f5
    (h3/build_ec.py): для val / test — все ленты val ∪ test, для train — случайные ленты train, прореженные до той же плотности
    (≤ 7169 в день). ref — строка ленты в общей таблице user_embedding: [b1_full/train, b1/val, b1/test] подряд."""
    pA, splitA, feedA, _, hlenA, _, hoffA = cache_arrays(SRC)
    FA, parts = len(feedA), []
    if kind == "train":
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nextrec_bench" / "h3"))
        import build_ec as E
        ids = np.sort(E.train_pool_feeds().to_numpy().astype(np.int32))
        # окно [d−3, d+4] у train целиком заполнено лентами, у val ∪ test — нет (6 заполненных дней из 9): пул train прорежен ещё раз
        # по хешу feed_id, чтобы доля строк с держателем совпала (без этого train 0.228 против val 0.138 / test 0.149)
        ids = ids[((ids.astype(np.uint64) * np.uint64(0x9E3779B1)) % np.uint64(1 << 20)) < POOL_KEEP * (1 << 20)]
        _, tsA, uidA, _ = feed_meta(pA, splitA)
        o = np.argsort(feedA)
        rows = np.sort(o[np.searchsorted(feedA[o], ids)])
        assert len(np.intersect1d(feedA[rows], ids)) == len(ids)
        ev = np.concatenate([np.arange(hoffA[r], hoffA[r + 1]) for r in rows])
        fi = np.repeat(rows, hlenA[rows])
        L = lambda k, q=pA: np.asarray(np.load(f"{q}/{k}.npy", mmap_mode="r")[ev])  # noqa: E731
        hit = np.asarray(np.load(f"{HIT}/hitem_{SRC}.npy", mmap_mode="r")[ev])
        parts.append((hit, tsA[fi], fi, ev - hoffA[fi], L("hev"), L("hsrc"), np.where(uidA[fi] > 0, uidA[fi], -2 - fi)))
    else:
        base = FA
        for tag in ("b1_val", "b1_test"):
            path, split, feed, mlen, hlen, coff, hoff = cache_arrays(tag)
            _, ts, uid, _ = feed_meta(path, split)
            fi = np.repeat(np.arange(len(feed)), hlen)
            parts.append((np.load(f"{HIT}/hitem_{tag}.npy"), ts[fi], base + fi, np.arange(hoff[-1]) - hoff[fi], np.load(f"{path}/hev.npy"),
                          np.load(f"{path}/hsrc.npy"), np.where(uid[fi] > 0, uid[fi], -2 - base - fi)))
            base += len(feed)
    it, ts, ref, pos, hev, hsrc, uid = (np.concatenate([p[i] for p in parts]) for i in range(7))
    o = np.lexsort((ts, it))
    o = o[it[o] > 0]
    it = it[o]
    first = np.flatnonzero(np.r_[True, it[1:] != it[:-1]])
    say(f"пул {kind}: рёбер {len(it):,}, объявлений {len(first):,}, лент {len(np.unique(ref)):,}")
    return dict(items=it[first].astype(np.int64), start=np.r_[first, len(it)].astype(np.int64), ts=ts[o].astype(np.int64), ref=ref[o].astype(np.int64),
                pos=pos[o].astype(np.int64), ev=np.maximum(hev[o], 0).astype(np.int64), src=np.maximum(hsrc[o], 0).astype(np.int64), uid=uid[o].astype(np.int64))


@njit(parallel=True, cache=True)
def sample_pool(item, coff, f_uid, f_ts, f_lo, f_hi, items, start, p_ts, p_ref, p_pos, p_ev, p_src, p_uid, K, walk, qf, qm, qn):
    for f in prange(len(coff) - 1):
        me, t, lo_t, hi_t = f_uid[f], f_ts[f], f_lo[f], f_hi[f]
        us = np.empty(K, np.int64)
        for r in range(coff[f], coff[f + 1]):
            x = item[r]
            j = np.searchsorted(items, x)
            if j >= len(items) or items[j] != x:
                continue
            a, b = start[j], start[j + 1]
            lo, hi = a, b
            while lo < hi:
                mid = (lo + hi) >> 1
                if p_ts[mid] < t:
                    lo = mid + 1
                else:
                    hi = mid
            i, jj, k, steps = lo - 1, lo, 0, 0
            while k < K and steps < walk:                      # ближайшие по времени ленты, раньше и позже моей
                li = i >= a and p_ts[i] >= lo_t
                rj = jj < b and p_ts[jj] < hi_t
                if not li and not rj:
                    break
                if li and (not rj or t - p_ts[i] <= p_ts[jj] - t):
                    e = i
                    i -= 1
                else:
                    e = jj
                    jj += 1
                steps += 1
                uu = p_uid[e]
                ok = uu != me
                for q in range(k):
                    if us[q] == uu:
                        ok = False
                if ok:
                    us[k] = uu
                    h = abs(p_ts[e] - t) / 3600.0
                    qf[r, k] = p_ref[e]
                    qm[r, k, 0], qm[r, k, 1], qm[r, k, 2] = p_pos[e], p_ev[e], p_src[e]
                    qm[r, k, 3] = min(15, int(np.log2(1.0 + h))) + (16 if p_ts[e] > t else 0)
                    k += 1
            qn[r] = k


def cmd_pool(tags):
    """Держатели из пула «других лент того же периода» (окно [d−3, d+4] дней, как у эха f5; позже моей ленты — тоже): до K
    ближайших по времени, по одному на пользователя. Файлы qf_ / qm_ / qn_<кэш>.npy — как gf_ / gm_ / gn_, но ссылка — строка
    общей таблицы user_embedding [b1_full/train, b1/val, b1/test], а четвёртое число — корзина разрыва во времени:
    min(15, floor(log2(1 + часы))) + 16, если лента держателя позже моей; qn — число взятых держателей."""
    meta = json.load(open(f"{GN}/meta.json")) if os.path.exists(f"{GN}/meta.json") else {}
    pools = {}
    for tag in tags:
        path, split, feed, mlen, hlen, coff, hoff = cache_arrays(tag)
        kind = "train" if split == "train" else "valtest"
        if kind not in pools:
            pools.clear()
            pools[kind] = pool_edges(kind)
        P = pools[kind]
        _, ts, uid, day = feed_meta(path, split)
        d0 = lambda d: (d + 20696) * 86400 - 10800  # noqa: E731  начало дня сентября по Москве
        n = int(coff[-1])
        qf, qm, qn = np.full((n, K), -1, np.int32), np.zeros((n, K, 4), np.uint8), np.zeros(n, np.int32)
        sample_pool(np.load(f"{path}/item.npy").astype(np.int64), coff, np.where(uid > 0, uid, -1).astype(np.int64), ts, d0(day - 3), d0(day + 5),
                    P["items"], P["start"], P["ts"], P["ref"], P["pos"], P["ev"], P["src"], P["uid"], K, WALK, qf, qm, qn)
        for k, v in (("qf", qf), ("qm", qm), ("qn", qn)):
            np.save(f"{GN}/{k}_{tag}.npy", v)
        ok = qf >= 0
        res = {"rows": n, "rows_with_holder": float((qn > 0).mean()), "holders_mean_covered": float(qn[qn > 0].mean()),
               "later_share": float((qm[..., 3][ok] >= 16).mean()), "hours_bucket_median": float(np.median(qm[..., 3][ok] % 16))}
        if split == "train":
            dd = np.repeat(day, mlen)
            res["by_day"] = {int(d): round(float((qn[dd == d] > 0).mean()), 4) for d in np.unique(day)}
        meta["pool_" + tag] = res
        say(tag, json.dumps(res))
        json.dump(meta, open(f"{GN}/meta.json", "w"), indent=1)


if __name__ == "__main__":
    {"index": cmd_index, "export": cmd_export, "pool": cmd_pool}[sys.argv[1]](sys.argv[2:])
