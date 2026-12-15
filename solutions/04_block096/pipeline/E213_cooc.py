"""E213 (H118), шаг 2. Таблица совместных появлений (варианты r/а/б/в) и скоры кандидатов val/test.

  python -I pipeline/E213_cooc.py --var r|a|b|c

Код E035_cooc.py, переписан потоком: строки таблицы для блока кандидатов строятся и сразу используются для скоринга,
вся таблица в памяти не хранится. Скоры те же: косинус w/(sqrt(Na*Nb)+10) max и сумма с затуханием 0.99^i, PPMI max
(положительная часть), links — число связанных событий истории. NaN: кандидата нет в последовательностях.
  r: последняя лента train на пользователя, симметрично, окно 50 (реплика E035)
  a: все ленты train пользователя (склейка от поздней к ранней, повтор объявления один раз), симметрично, окно 50
  b: a + пул историй val ∪ test по идентичности (user_id, для 0 — лента); вклад своей идентичности вычитается
  c: a, направленные связи: событие h даёт вес кандидату c, только если c новее h не дальше 10 (1/d)
Последовательности: data/cache/E213 (analysis/E213_build.py). Выход: runs/213_cooc2/{var}_{val,test}_{all,ev1}.parquet.
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache" / "E213"
RUN = ROOT / "runs" / "213_cooc2"
RUN.mkdir(parents=True, exist_ok=True)
SHRINK, DECAY = 10.0, 0.99
THREADS = 5
VARS = {"r": ("last", False, False, 50), "a": ("all", False, False, 50), "b": ("all", True, False, 50), "c": ("all", False, True, 10)}
t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:5.0f}c]", *a, flush=True)


@njit(nogil=True)
def compact(seq_start, seq_len, seq_item, seq_type, want_type, kid_map, stamp, s_off):
    """Повторы внутри последовательности убрать (остаётся первое = самое новое событие), оставить айтемы kid_map.
    Позиция считается по всем оставшимся после очистки событиям, как в E035."""
    n = 0
    cap = 1 << 24
    ev_kid = np.empty(cap, np.int32)
    ev_pos = np.empty(cap, np.int32)
    ev_seq = np.empty(cap, np.int32)
    for s in range(len(seq_len)):
        pos = 0
        sg = s + s_off
        p = seq_start[s]
        for j in range(p, p + seq_len[s]):
            if want_type > 0 and seq_type[j] != want_type:
                continue
            it = seq_item[j]
            if it <= 0 or stamp[it] == sg + 1:
                continue
            stamp[it] = sg + 1
            k = kid_map[it]
            if k >= 0:
                if n == cap:
                    cap *= 2
                    ev_kid = np.resize(ev_kid, cap)
                    ev_pos = np.resize(ev_pos, cap)
                    ev_seq = np.resize(ev_seq, cap)
                ev_kid[n] = k
                ev_pos[n] = pos
                ev_seq[n] = sg
                n += 1
            pos += 1
    return ev_kid[:n].copy(), ev_pos[:n].copy(), ev_seq[:n].copy()


@njit(nogil=True)
def bsearch(arr, lo, hi, x):
    while lo < hi:
        mid = (lo + hi) >> 1
        if arr[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(nogil=True)
def block(lo, hi, K, occ_ptr, occ, ev_kid, ev_pos, ev_seq, window, directed,
          crp, rorder, row_feed, hist_ptr, hist_kid, hist_type, want, N, logT, shrink, powers,
          feed_pseq, pseg_ptr, pk, pp, cmax, csum, pmax, links):
    acc = np.zeros(K, np.float32)
    touched = np.empty(K, np.int32)
    n_ev = len(ev_kid)
    npow = len(powers)
    for a in range(lo, hi):
        if crp[a + 1] == crp[a] or N[a] == 0:
            continue
        nt = 0
        for e in occ[occ_ptr[a] : occ_ptr[a + 1]]:
            s, p = ev_seq[e], ev_pos[e]
            if not directed:
                j = e - 1
                while j >= 0 and ev_seq[j] == s and p - ev_pos[j] <= window:
                    b = ev_kid[j]
                    if acc[b] == 0:
                        touched[nt] = b
                        nt += 1
                    acc[b] += 1.0 / (p - ev_pos[j])
                    j -= 1
            # вперёд по массиву = старше по времени: h старше кандидата
            j = e + 1
            while j < n_ev and ev_seq[j] == s and ev_pos[j] - p <= window:
                b = ev_kid[j]
                if acc[b] == 0:
                    touched[nt] = b
                    nt += 1
                acc[b] += 1.0 / (ev_pos[j] - p)
                j += 1
        for q in range(crp[a], crp[a + 1]):
            r = rorder[q]
            f = row_feed[r]
            ps = feed_pseq[f]
            Na = float(N[a])
            pa = -1
            if ps >= 0:
                l0, l1 = pseg_ptr[ps], pseg_ptr[ps + 1]
                k = bsearch(pk, l0, l1, a)
                if k < l1 and pk[k] == a:
                    pa = pp[k]
                    Na -= 1.0
            if Na <= 0:
                continue
            bc, sc, bp = 0.0, 0.0, 0.0
            nl = 0
            for i in range(hist_ptr[f], hist_ptr[f + 1]):
                b = hist_kid[i]
                if b < 0 or (want > 0 and hist_type[i] != want):
                    continue
                w = float(acc[b])
                if w <= 0:
                    continue
                Nb = float(N[b])
                if ps >= 0:
                    l0, l1 = pseg_ptr[ps], pseg_ptr[ps + 1]
                    k = bsearch(pk, l0, l1, b)
                    if k < l1 and pk[k] == b:
                        Nb -= 1.0
                        if pa >= 0:
                            dd = pp[k] - pa
                            if not directed and dd < 0:
                                dd = -dd
                            if dd > 0 and dd <= window:
                                w -= 1.0 / dd
                if w < 1e-3 or Nb <= 0:
                    continue
                ii = i - hist_ptr[f]
                d = powers[ii] if ii < npow else 0.0
                c = w / (np.sqrt(Na * Nb) + shrink)
                if c * d > bc:
                    bc = c * d
                sc += c * d
                pm = np.log(w) + logT - np.log(Na * Nb)
                if pm * d > bp:
                    bp = pm * d
                nl += 1
            cmax[r] = bc
            csum[r] = sc
            pmax[r] = bp
            links[r] = min(nl, 30000)
        for i in range(nt):
            acc[touched[i]] = 0
    return 0


def list_arrays(d, col):
    lens = d[col].list.len().fill_null(0).to_numpy().astype(np.int64)
    ptr = np.r_[0, np.cumsum(lens)]
    vals = d.select(pl.col(col).list.explode(keep_nulls=False, empty_as_null=False))[col].fill_null(0).to_numpy()
    assert len(vals) == ptr[-1]
    return ptr, vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--var", required=True, choices=list(VARS))
    args = ap.parse_args()
    seqs, use_pool, directed, window = VARS[args.var]
    log("вариант", args.var, seqs, "пул", use_pool, "направленные", directed, "окно", window)

    tr_item = np.load(CACHE / "tr_item.npy")
    tr_type = np.load(CACHE / "tr_type.npy")
    flen = np.load(CACHE / "tr_flen.npy")
    unf = np.load(CACHE / "tr_unf.npy")
    foff = np.r_[0, np.cumsum(flen)]
    ufirst = np.r_[0, np.cumsum(unf)[:-1]]
    tr_start = foff[ufirst].astype(np.int64)
    if seqs == "last":
        tr_len = flen[ufirst].astype(np.int64)
    else:
        tr_len = np.add.reduceat(flen, ufirst).astype(np.int64)
    n_tr = len(tr_len)

    # val + test: ленты подряд (сначала val), строки кандидатов подряд
    parts = [pl.read_parquet(CACHE / f"{sp}_lists.parquet") for sp in ("val", "test")]
    nfeeds = [p.height for p in parts]
    d = pl.concat([p.select("feed_id", "key", "item_id", "history__item_id", "history__event_type") for p in parts])
    feed_ptr, cand = list_arrays(d, "item_id")
    hist_ptr, hist = list_arrays(d, "history__item_id")
    _, htype = list_arrays(d, "history__event_type")
    htype = htype.astype(np.int8)
    F, R = d.height, len(cand)
    row_feed = np.repeat(np.arange(F, dtype=np.int32), np.diff(feed_ptr))

    mid = int(max(tr_item.max(), cand.max(), hist.max())) + 1
    cand_u = np.unique(cand)
    all_u = np.union1d(cand_u, np.unique(hist))
    all_u = all_u[all_u > 0]
    K = len(all_u)
    kid_map = np.full(mid, -1, np.int32)
    kid_map[all_u] = np.arange(K, dtype=np.int32)
    cand_kid = np.where(cand > 0, kid_map[np.maximum(cand, 0)], -1).astype(np.int32)
    hist_kid = np.where(hist > 0, kid_map[np.maximum(hist, 0)], -1).astype(np.int32)
    ok = cand_kid >= 0
    rorder = np.flatnonzero(ok)[np.argsort(cand_kid[ok], kind="stable")].astype(np.int64)
    crp = np.r_[0, np.cumsum(np.bincount(cand_kid[ok], minlength=K))].astype(np.int64)
    log("айтемов в скоринге", K, "строк", R, "лент", F, "последовательностей train", n_tr)

    if use_pool:
        p_item = np.load(CACHE / "pool_item.npy")
        p_type = np.load(CACHE / "pool_type.npy")
        p_len = np.load(CACHE / "pool_len.npy")
        p_key = np.load(CACHE / "pool_key.npy")
        p_start = np.r_[0, np.cumsum(p_len)[:-1]].astype(np.int64)
        fk = d["key"].to_numpy()
        gi = np.searchsorted(p_key, fk)
        assert (p_key[gi] == fk).all()
        feed_pseq_local = gi.astype(np.int64)
        log("пул: последовательностей", len(p_len), "событий", int(p_len.sum()))

    summary = {"var": args.var, "seqs": seqs, "pool": use_pool, "directed": directed, "window": window, "K": K, "tables": {}}
    powers = DECAY ** np.arange(512, dtype=np.float64)
    for tname, want in [("all", 0), ("ev1", 1)]:
        stamp = np.zeros(mid, np.int32)
        ev_kid, ev_pos, ev_seq = compact(tr_start, tr_len, tr_item, tr_type, want, kid_map, stamp, 0)
        n_seq = n_tr
        T = float((tr_len > 0).sum())
        feed_pseq = np.full(F, -1, np.int64)
        pseg_ptr = np.zeros(1, np.int64)
        pk = np.zeros(1, np.int32)
        pp = np.zeros(1, np.int32)
        if use_pool:
            k2, p2, s2 = compact(p_start, p_len, p_item, p_type, want, kid_map, stamp, n_tr)
            # отрезки событий каждой последовательности пула, внутри отрезка — по kid
            n_pool = len(p_len)
            pseg_ptr = np.searchsorted(s2, n_tr + np.arange(n_pool + 1)).astype(np.int64)
            o = np.lexsort((k2, s2))
            pk, pp = k2[o].copy(), p2[o].copy()
            feed_pseq = feed_pseq_local.copy()
            ev_kid, ev_pos, ev_seq = np.concatenate([ev_kid, k2]), np.concatenate([ev_pos, p2]), np.concatenate([ev_seq, s2])
            T += float((p_len > 0).sum())
            n_seq += n_pool
            del k2, p2, s2
        del stamp
        N = np.bincount(ev_kid, minlength=K).astype(np.int32)
        occ = np.argsort(ev_kid, kind="stable").astype(np.int64)
        occ_ptr = np.r_[0, np.cumsum(N.astype(np.int64))]
        log(tname, "событий на нужных айтемах", len(ev_kid), "кандидатов с N>0", int((N[cand_kid[ok]] > 0).sum()), "T", T)

        cmax = np.full(R, np.nan, np.float32)
        csum = np.full(R, np.nan, np.float32)
        pmax = np.full(R, np.nan, np.float32)
        links = np.zeros(R, np.int16)
        # блоки по весу: события + строки
        wgt = np.diff(occ_ptr) * (2 * window) + np.diff(crp) * 200
        cw = np.r_[0, np.cumsum(wgt)]
        edges = np.unique(np.r_[0, np.searchsorted(cw, np.linspace(0, cw[-1], 600)), K])
        logT = float(np.log(T))

        def run(i):
            return block(int(edges[i]), int(edges[i + 1]), K, occ_ptr, occ, ev_kid, ev_pos, ev_seq, window, directed,
                         crp, rorder, row_feed, hist_ptr, hist_kid, htype, want, N, logT, SHRINK, powers,
                         feed_pseq, pseg_ptr, pk, pp, cmax, csum, pmax, links)

        with ThreadPoolExecutor(THREADS) as ex:
            list(ex.map(run, range(len(edges) - 1)))
        fid = np.repeat(d["feed_id"].to_numpy(), np.diff(feed_ptr))
        lo = 0
        for sp, nf in zip(("val", "test"), nfeeds):
            r0, r1 = int(feed_ptr[lo]), int(feed_ptr[lo + nf])
            pl.DataFrame({"feed_id": fid[r0:r1], "item_id": cand[r0:r1], "cmax": cmax[r0:r1], "csum": csum[r0:r1],
                          "pmax": pmax[r0:r1], "links": links[r0:r1]}).write_parquet(RUN / f"{args.var}_{sp}_{tname}.parquet")
            known = float(np.mean(~np.isnan(cmax[r0:r1])))
            linked = float(np.mean(links[r0:r1] > 0))
            summary["tables"][f"{tname}_{sp}"] = {"known": round(known, 4), "linked": round(linked, 4)}
            log(tname, sp, f"известных {known:.4f}", f"связанных {linked:.4f}")
            lo += nf
        summary["tables"][tname] = {"events": int(len(ev_kid)), "T": T}
        del ev_kid, ev_pos, ev_seq, occ, N
    (RUN / f"{args.var}_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    log("готово")


if __name__ == "__main__":
    main()
