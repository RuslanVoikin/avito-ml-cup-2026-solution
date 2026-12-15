#! /usr/bin/env python3
"""Совместные появления (первые 8 столбцов pack) «с отставанием»: у строк train таблица так же стара, как у val и test.

В обычном `pack` таблица совместных появлений строки train собрана по историям всех лент train — в том числе лент того же
и будущих дней. Для val и test она кончается 19.09, то есть отстаёт на 3–10 дней. Из-за этого кандидатов, связанных с
историей (all_links > 0), у случайных лент train 21–26%, на val 15–17%, на test 14–15%: модель учится на свежей таблице,
а применяется на устаревшей. `build_pack_lag.py` уже исправил это для COEC и it_n; здесь то же для совместных появлений.

Таблица ленты train дня d строится по тому же отставанию и направлению, что выбрал ей `build_pack_lag.py` с PACK_WIN=12
(читаются из `data/cache/H3F/lg12_<кэш>.npy`, чтобы вход модели `h3_lg12` и таблица не расходились):
- назад (как у val / test): только ленты train дней ≤ d − отставание; прошлые ленты своего пользователя остаются в таблице;
- вперёд (лента в первые дни, прошлого нет): только ленты train дней ≥ d + отставание; последовательность своего
  пользователя вычитается из пар и счётчиков, иначе его поздние истории выдают клик оцениваемой ленты.
Последовательность пользователя — истории его лент, склеенные от поздней к ранней (вариант «а» E213), поэтому ленты
нужных дней лежат в ней подряд и отдельный кэш не нужен: берётся кусок `data/cache/E213/tr_item.npy`.
Окно 50, формулы, вычитание и log1p — те же, что в `pipeline/E213_cooc.py`, `analysis/E236_pkg_feats.py` и `build_pack.py`.
Разных таблиц немного: по одной на последний день окна (назад, 7–14) и на первый день окна (вперёд, 9–18).

Пишет `data/cache/HEUR/packlag12c_<кэш>.npy` — копию `packlag12_<кэш>.npy`, где у строк train столбцы 0–7 посчитаны по
таблице с отставанием (ленты дней вне train — нули). Для val и test таблица прежняя (весь train), файл — просто копия.
Таблица «назад» у train короче, чем у val и test: 2–9 дней против 12. Поэтому связанных кандидатов у случайных лент
train «назад» 8–15% (в среднем 11.5%); при равных глубине и отставании доля совпадает с val (9 дней, 3 дня: 15.9% и 15.7%).

    python nextrec_bench/build_cooc_lag.py [BM_train b1_val b1_test b1_full_train]"""
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from E213_cooc import DECAY, SHRINK, block, compact, list_arrays  # noqa: E402

from build_pack_lag import H3, OUT, SPL, R, feed_days, say  # noqa: E402

E213, LISTS = f"{R}/data/cache/E213", f"{R}/data/cache/E236/tr_lists_all.parquet"
SRC, DST, GRP = "packlag12", "packlag12c", "lg12"
WINDOW, THREADS, BLOCKS = 50, 12, 600


def sequences():
    """Истории лент train в порядке E213 (пользователь, время убыв., лента убыв.) и день сентября каждой ленты."""
    flen, unf = np.load(f"{E213}/tr_flen.npy"), np.load(f"{E213}/tr_unf.npy")
    m = pl.scan_parquet(LISTS).select("feed_id", "timestamp", "user_id", pl.col("history__item_id").list.len().alias("n")).filter(pl.col("user_id") > 0).collect()
    ts, user = m["timestamp"].to_numpy().astype(np.int64), m["user_id"].to_numpy()
    o = np.lexsort((-m["feed_id"].to_numpy().astype(np.int64), -ts, user))
    ufirst = np.r_[0, np.cumsum(unf)[:-1]]
    uids = user[o][ufirst]
    assert (m["n"].to_numpy()[o] == flen).all() and len(np.unique(user)) == len(unf) and (np.diff(uids) > 0).all(), "порядок лент не тот, что в кэше E213"
    item = np.load(f"{E213}/tr_item.npy")
    return SimpleNamespace(item=item, typ=np.load(f"{E213}/tr_type.npy"), foff=np.r_[0, np.cumsum(flen)], ufirst=ufirst,
                           day=(ts[o] + 10800) // 86400 - 20696, uids=uids, mid=int(item.max()) + 1)


def table(S, lo, hi):
    """Кусок последовательности каждого пользователя из лент дней lo..hi: начало и длина в S.item."""
    a = S.ufirst + np.add.reduceat((S.day > hi).astype(np.int64), S.ufirst)
    b = a + np.add.reduceat(((S.day >= lo) & (S.day <= hi)).astype(np.int64), S.ufirst)
    return S.foff[a], S.foff[b] - S.foff[a]


def spans(off, fs):
    """Номера элементов лент fs в массиве, склеенном по лентам с границами off."""
    n = off[fs + 1] - off[fs]
    return np.repeat(off[fs] - np.r_[0, np.cumsum(n)[:-1]], n) + np.arange(int(n.sum()))


def score(S, start, length, cand, clen, hist, htype, hlen, own):
    """Столбцы 0–7 pack для кандидатов лент (cand, clen подряд по лентам; история ленты — hist, htype, hlen) по таблице
    из последовательностей (start, length). own — номер последовательности пользователя ленты, если её вычитать, иначе −1."""
    u = np.union1d(cand, hist)
    u = u[u > 0]
    K = len(u)
    kid = np.full(max(S.mid, int(u[-1]) + 1), -1, np.int32)
    kid[u] = np.arange(K, dtype=np.int32)
    cand_kid = np.where(cand > 0, kid[np.maximum(cand, 0)], -1).astype(np.int32)
    hist_kid = np.where(hist > 0, kid[np.maximum(hist, 0)], -1).astype(np.int32)
    ok = cand_kid >= 0
    rorder = np.flatnonzero(ok)[np.argsort(cand_kid[ok], kind="stable")].astype(np.int64)
    crp = np.r_[0, np.cumsum(np.bincount(cand_kid[ok], minlength=K))].astype(np.int64)
    row_feed = np.repeat(np.arange(len(clen), dtype=np.int32), clen)
    hist_ptr = np.r_[0, np.cumsum(hlen)].astype(np.int64)
    need = np.zeros(len(length), bool)
    need[own[own >= 0]] = True
    logT = float(np.log((length > 0).sum()))
    powers = DECAY ** np.arange(512, dtype=np.float64)
    out = np.zeros((len(cand), 8), np.float32)
    for v, want in enumerate((0, 1)):   # все события истории / только события типа 1
        ev_kid, ev_pos, ev_seq = compact(start, length, S.item, S.typ, want, kid, np.zeros(len(kid), np.int32), 0)
        # события последовательностей своих пользователей: отрезок на последовательность, внутри — по объявлению
        m = np.flatnonzero(need[ev_seq])
        m = m[np.lexsort((ev_kid[m], ev_seq[m]))]
        pk, pp = ev_kid[m], ev_pos[m]
        pseg_ptr = np.searchsorted(ev_seq[m], np.arange(len(length) + 1)).astype(np.int64)
        N = np.bincount(ev_kid, minlength=K).astype(np.int32)
        occ = np.argsort(ev_kid, kind="stable").astype(np.int64)
        occ_ptr = np.r_[0, np.cumsum(N.astype(np.int64))]
        cmax, csum, pmax = (np.full(len(cand), np.nan, np.float32) for _ in range(3))
        links = np.zeros(len(cand), np.int16)
        cw = np.r_[0, np.cumsum(np.diff(occ_ptr) * (2 * WINDOW) + np.diff(crp) * 200)]   # вес блока: события + строки
        edges = np.unique(np.r_[0, np.searchsorted(cw, np.linspace(0, cw[-1], BLOCKS)), K])

        def run(i):
            block(int(edges[i]), int(edges[i + 1]), K, occ_ptr, occ, ev_kid, ev_pos, ev_seq, WINDOW, False,
                  crp, rorder, row_feed, hist_ptr, hist_kid, htype, want, N, logT, SHRINK, powers,
                  own, pseg_ptr, pk, pp, cmax, csum, pmax, links)

        with ThreadPoolExecutor(THREADS) as ex:
            list(ex.map(run, range(len(edges) - 1)))
        out[:, 4 * v:4 * v + 4] = np.nan_to_num(np.c_[cmax, csum, pmax, links], nan=0.0)
    out[:, 1::2] = np.log1p(np.maximum(out[:, 1::2], 0))   # csum и links, как в build_pack.py
    return out


def main():
    S = None
    for tag, (path, split) in SPL.items():
        if len(sys.argv) > 1 and tag not in sys.argv[1:]:
            continue
        shutil.copyfile(f"{OUT}/{SRC}_{tag}.npy", f"{OUT}/{DST}_{tag}.npy")
        if split != "train":
            say(tag, "таблица прежняя (весь train): копия", f"{SRC}_{tag}.npy")
            continue
        S = S or sequences()
        say(f"последовательностей {len(S.ufirst):,}, лент {len(S.day):,}, событий {len(S.item):,}")
        feed, day = feed_days(path, split)
        mlen = np.load(f"{path}/mlen.npy").astype(np.int64)
        assert mlen.min() > 0
        coff = np.r_[0, np.cumsum(mlen)]
        item = np.load(f"{path}/item.npy", mmap_mode="r")
        X = np.load(f"{OUT}/{DST}_{tag}.npy", mmap_mode="r+")
        # окно ленты, как его выбрал build_pack_lag.py: расстояние до окна, вперёд ли, есть ли окно
        G = np.load(f"{H3}/{GRP}_{tag}.npy", mmap_mode="r")[coff[:-1]]
        dist, fwd, has = np.rint(G[:, 0] * 10).astype(np.int64), G[:, 1] > 0.5, G[:, 2] > 0
        edge = np.where(fwd, day + dist, day - dist)   # первый день окна (вперёд) или последний (назад)
        d = pl.scan_parquet(LISTS).select("feed_id", "user_id", "history__item_id", "history__event_type").filter(pl.col("feed_id").is_in(feed)).collect()
        d = pl.DataFrame({"feed_id": feed}).join(d, on="feed_id", how="left", maintain_order="left")
        hoff, hist = list_arrays(d, "history__item_id")
        htype = list_arrays(d, "history__event_type")[1].astype(np.int8)
        user = d["user_id"].to_numpy()
        del d
        own = np.where(user > 0, np.searchsorted(S.uids, user).clip(0, len(S.uids) - 1), -1).astype(np.int64)
        assert (S.uids[own[user > 0]] == user[user > 0]).all()
        X[spans(coff, np.flatnonzero(~has)), :8] = 0   # дни вне train (15, 20): таблицы нет
        say(tag, f"лент {len(feed):,}, строк {len(item):,}, событий истории {len(hist):,}, лент без окна {int((~has).sum())}")
        stat = np.zeros((2, 16, 4), np.int64)   # [вперёд, расстояние в днях]: лент, строк, строк с all_links > 0, строк с ev1_links > 0
        for f in (0, 1):
            for e in np.unique(edge[has & (fwd == f)]):
                fs = np.flatnonzero(has & (fwd == f) & (edge == e))
                rows, hrow = spans(coff, fs), spans(hoff, fs)
                start, length = table(S, e, 99) if f else table(S, 0, e)
                B = score(S, start, length, np.asarray(item[rows]), mlen[fs], hist[hrow], htype[hrow], np.diff(hoff)[fs],
                          own[fs] if f else np.full(len(fs), -1, np.int64))
                X[rows, :8] = B
                dr = np.repeat(dist[fs], mlen[fs])
                stat[f, :, 0] += np.bincount(dist[fs], minlength=16)
                for k, col in enumerate((None, 3, 7), 1):
                    stat[f, :, k] += np.bincount(dr, weights=None if col is None else B[:, col] > 0, minlength=16).astype(np.int64)
                say(tag, f"{'вперёд, дни ≥' if f else 'назад, дни ≤'} {e}: событий в таблице {int(length.sum()):,}, лент {len(fs):,}, строк {len(rows):,}, "
                         f"со связями all {(B[:, 3] > 0).mean():.3f}, ev1 {(B[:, 7] > 0).mean():.3f}")
        X.flush()
        say(tag, "направление, расстояние до окна: лент, доля строк со связями all / ev1")
        for f in (0, 1):
            for L in np.flatnonzero(stat[f, :, 0]):
                nf, nr, na, ne = stat[f, L]
                print(f"    {'вперёд' if f else 'назад '} {L:>2}: лент {nf:>9,}  all {na / nr:.3f}  ev1 {ne / nr:.3f}", flush=True)


if __name__ == "__main__":
    main()
