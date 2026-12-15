"""Группа ec: «эхо f5» — дрейф f1..f5 объявления-кандидата к следующему показу ДРУГОМУ пользователю (серая зона, E140).

Строка = (лента, время t, пользователь u, объявление i, значения f1..f5 в своей ленте).
Пул «других показов»:
  val/test — все кандидаты val ∪ test (flat_val ∪ flat_test, 43 018 лент, ~7.2 тыс. лент в заполненный день), как E140;
  train    — найденные случайные ленты train (post > 0.5, runs/064_random_train/select2), прореженные по хешу feed_id
             до той же плотности: ≤ 7170 лент на день (43 018 / 6 заполненных дней val ∪ test).
Окно по дням МСК для всех сплитов одно: показы пула в днях [d−3, d+4] (как E236), свой uid исключён
(uid = user_id, для user_id = 0 — −feed_id), строго ts' > t (следующий) и ts' < t (предыдущий).

Колонки (NaN -> 0, float16):
  ec_up     f5(след.) > f5(своё)                       — флаг эха E140 (dn_up)
  ec_dn     f5(след.) − f5(своё)
  ec_lr     ln((f5(след.)+0.02)/(f5(своё)+0.02))
  ec_down   f5(след.) < f5(своё)
  ec_up72   ec_up и интервал до след. показа < 72 ч  (прокси test, E140)
  ec_lgap   ln(1 + часы до след. показа)
  ec_miss   1, если следующего показа другому в окне нет
  ec_nafter ln(1 + число более поздних показов другим в окне)
  ec_dp     f5(своё) − f5(пред.)                       — причинный аналог
  ec_pup    f5(своё) > f5(пред.)
  ec_pmiss  1, если предыдущего показа другому в окне нет
  ec_nbef   ln(1 + число более ранних показов другим в окне)
  + ec_down_f{k} (f_k(след.) < f_k(своё)), ec_dn_f{k} (разность) для f1, f3 (EXTRA; проба на val: у f1/f3 сигнал в
    падении, AUC внутри 0.517 против 0.514 у роста f5; f2 ~0.504, f4 монотонно растёт — часы, пропущены)

  python -I nextrec_bench/h3/build_ec.py probe                 # val: дрейф f1..f5, AUC внутри ленты (окно и полный пул)
  python -I nextrec_bench/h3/build_ec.py build b1_val b1_test BM_train   # (b1_full_train — тот же код, 247 млн строк)
  python -I nextrec_bench/h3/build_ec.py check                 # покрытие/средние, интервалы, сигнал на val (и выборке train)
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

R = Path(__file__).resolve().parents[2]
OUT = R / "data/cache/H3F"
TMP = OUT / "tmp_ec"
P = R / "data/cache/portal"
SPL = {"b1_full_train": (R / "data/cache/b1_full/train", "train"), "BM_train": (R / "data/cache/BM/train", "train"),
       "b1_val": (R / "data/cache/b1/val", "val"), "b1_test": (R / "data/cache/b1/test", "test")}
OFF = 1_700_000_000
LO_D, HI_D = 3, 4          # окно [d−3, d+4] дней МСК
PER_DAY = 43018 // 6       # 7169 лент в день: плотность val ∪ test
EXTRA = [int(x) for x in os.environ.get("EC_EXTRA", "0,2").split(",") if x]   # индексы f (0..3) для доп. колонок: по пробе f1, f3
CH = 8_000_000
FC = ["f1", "f2", "f3", "f4", "f5"]
t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


def names():
    n = ["ec_up", "ec_dn", "ec_lr", "ec_down", "ec_up72", "ec_lgap", "ec_miss", "ec_nafter", "ec_dp", "ec_pup", "ec_pmiss", "ec_nbef"]
    for k in EXTRA:
        n += [f"ec_down_f{k + 1}", f"ec_dn_f{k + 1}"]
    return n


def uid_of(user, feed):
    return np.where(user > 0, user.astype(np.int64), -feed.astype(np.int64))


def mkpool(df):
    """df: feed_id, timestamp, user_id, item_id, f1..f5 -> отсортированный по (item, ts) пул."""
    it = df["item_id"].to_numpy().astype(np.int64)
    ts = df["timestamp"].to_numpy().astype(np.int64)
    key = (it << 32) | (ts - OFF)
    o = np.argsort(key, kind="stable")
    return dict(key=key[o], ts=ts[o], uid=uid_of(df["user_id"].to_numpy(), df["feed_id"].to_numpy())[o],
                f=np.stack([df[c].to_numpy().astype(np.float32) for c in FC], 1)[o])


def pool_valtest():
    cols = ["feed_id", "timestamp", "user_id", "item_id"] + FC
    return mkpool(pl.concat([pl.read_parquet(P / f"flat_{s}.parquet", columns=cols) for s in ("val", "test")]))


def train_pool_feeds():
    sel = pl.read_parquet(R / "runs/064_random_train/select2.parquet").with_columns(((pl.col("post2_A") + pl.col("post2_B")) / 2).alias("post"))
    fe = pl.read_parquet(R / "data/cache/E236/tr_lists_all.parquet", columns=["feed_id", "day"])
    fe = fe.join(sel.filter(pl.col("post") > 0.5).select("feed_id"), on="feed_id")
    h = (fe["feed_id"].to_numpy().astype(np.uint64) * np.uint64(2654435761)) % np.uint64(1 << 32)
    fe = fe.with_columns(pl.Series("h", h)).sort("day", "h").with_columns(pl.int_range(pl.len()).over("day").alias("r"))
    keep = fe.filter(pl.col("r") < PER_DAY)
    log("train pool: random feeds", fe.height, "kept", keep.height, keep.group_by("day").len().sort("day").rows())
    return keep["feed_id"]


def pool_train():
    ids = train_pool_feeds()
    cols = ["feed_id", "timestamp", "user_id", "item_id"] + FC
    # flat_train — лишь выборка лент, поэтому сырые импрессии train (списки) с explode
    df = (pl.scan_parquet(str(R / "data/competition/train/impressions/*.parquet")).select(cols)
          .filter(pl.col("feed_id").is_in(ids.implode())).collect().explode(["item_id"] + FC, empty_as_null=True))
    log("train pool rows", df.height, "feeds", df["feed_id"].n_unique())
    return mkpool(df)


def drift(PL, item, ts, uid, f, day, window=True, maxstep=40):
    """Следующий/предыдущий показ другому в пуле. Возвращает dict массивов (индексы −1 = нет)."""
    it = item.astype(np.int64)
    ts = ts.astype(np.int64)
    pk, puid = PL["key"], PL["uid"]
    q = (it << 32) | (ts - OFF)
    if window:
        ws = (day.astype(np.int64) - LO_D) * 86400 - 10800
        we = (day.astype(np.int64) + HI_D + 1) * 86400 - 10800
    else:
        ws = np.full(len(it), OFF + 1)
        we = np.full(len(it), OFF + (1 << 31))
    i0 = np.searchsorted(pk, q, "right")
    iend = np.searchsorted(pk, (it << 32) | (we - OFF), "left")
    j0 = np.searchsorted(pk, q, "left") - 1
    jbeg = np.searchsorted(pk, (it << 32) | (ws - OFF), "left")
    n = len(it)
    nx = np.full(n, -1, np.int64)
    cur = i0.copy()
    for _ in range(maxstep):
        act = (nx < 0) & (cur < iend)
        if not act.any():
            break
        a = np.flatnonzero(act)
        good = puid[cur[a]] != uid[a]
        nx[a[good]] = cur[a[good]]
        cur[a[~good]] += 1
    pv = np.full(n, -1, np.int64)
    cur = j0.copy()
    for _ in range(maxstep):
        act = (pv < 0) & (cur >= jbeg)
        if not act.any():
            break
        a = np.flatnonzero(act)
        good = puid[cur[a]] != uid[a]
        pv[a[good]] = cur[a[good]]
        cur[a[~good]] -= 1
    own_a = np.where(nx >= 0, nx - i0, np.maximum(iend - i0, 0))
    own_b = np.where(pv >= 0, j0 - pv, np.maximum(j0 - jbeg + 1, 0))
    n_after = np.maximum(iend - i0 - own_a, 0)
    n_bef = np.maximum(j0 - jbeg + 1 - own_b, 0)
    return dict(nx=nx, pv=pv, n_after=n_after, n_bef=n_bef, ts=ts, f=f)


def feats(PL, r):
    nx, pv, f = r["nx"], r["pv"], r["f"]
    hn, hp = nx >= 0, pv >= 0
    fn = PL["f"][np.maximum(nx, 0)]
    fp = PL["f"][np.maximum(pv, 0)]
    gap = np.where(hn, (PL["ts"][np.maximum(nx, 0)] - r["ts"]) / 3600.0, np.nan)
    c5, n5, p5 = f[:, 4].astype(np.float64), fn[:, 4].astype(np.float64), fp[:, 4].astype(np.float64)
    dn = np.where(hn, n5 - c5, 0.0)
    dp = np.where(hp, c5 - p5, 0.0)
    up = (hn & (dn > 0)).astype(np.float64)
    cols = [up, dn, np.where(hn, np.log((n5 + 0.02) / (c5 + 0.02)), 0.0), (hn & (dn < 0)).astype(np.float64),
            up * (np.nan_to_num(gap, nan=1e9) < 72), np.where(hn, np.log1p(np.maximum(gap, 0)), 0.0), (~hn).astype(np.float64),
            np.log1p(r["n_after"]), dp, (hp & (dp > 0)).astype(np.float64), (~hp).astype(np.float64), np.log1p(r["n_bef"])]
    for k in EXTRA:
        d = np.where(hn, fn[:, k].astype(np.float64) - f[:, k], 0.0)
        cols += [(hn & (d < 0)).astype(np.float64), d]
    X = np.stack(cols, 1)
    return np.clip(np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0), -6e4, 6e4).astype(np.float16), gap


def feed_meta(split, feeds):
    """feed_id -> (timestamp, uid, day) для лент кэша."""
    if split == "train":
        m = pl.read_parquet(R / "data/cache/E236/tr_lists_all.parquet", columns=["feed_id", "timestamp", "user_id"])
    else:
        m = pl.read_parquet(P / f"flat_{split}.parquet", columns=["feed_id", "timestamp", "user_id"]).unique("feed_id")
    m = m.sort("feed_id")
    fid = m["feed_id"].to_numpy()
    ix = np.searchsorted(fid, feeds)
    assert (fid[np.minimum(ix, len(fid) - 1)] == feeds).all(), "feed missing in meta"
    ts = m["timestamp"].to_numpy()[ix].astype(np.int64)
    return ts, uid_of(m["user_id"].to_numpy()[ix], feeds), ((ts + 10800) // 86400).astype(np.int32)


def build(tags):
    OUT.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    nm = names()
    (OUT / "ec_names.json").write_text(json.dumps(nm))
    pools = {}
    for tag in tags:
        path, split = SPL[tag]
        kind = "train" if split == "train" else "vt"
        if kind not in pools:
            pools.clear()
            pools[kind] = pool_train() if kind == "train" else pool_valtest()
            log("pool", kind, "rows", len(pools[kind]["key"]))
        PL = pools[kind]
        feed = np.load(path / "feed.npy")
        ml = np.load(path / "mlen.npy").astype(np.int64)
        item = np.load(path / "item.npy", mmap_mode="r")
        fa = np.load(path / "f.npy", mmap_mode="r")
        fts, fuid, fday = feed_meta(split, feed)
        N = len(item)
        assert ml.sum() == N
        fo = np.r_[0, np.cumsum(ml)]
        tmpf = OUT / f"ec_{tag}.tmp.npy"
        X = np.lib.format.open_memmap(tmpf, "w+", np.float16, (N, len(nm)))
        gaps = []
        # чанки по границам лент
        edges = np.unique(np.r_[np.searchsorted(fo, np.arange(0, N, CH)), len(feed)])
        for a, b in zip(edges[:-1], edges[1:]):
            lo, hi = fo[a], fo[b]
            rep = ml[a:b]
            r = drift(PL, np.asarray(item[lo:hi]), np.repeat(fts[a:b], rep), np.repeat(fuid[a:b], rep),
                      np.asarray(fa[lo:hi]), np.repeat(fday[a:b], rep))
            B, gap = feats(PL, r)
            X[lo:hi] = B
            gaps.append(gap[::5].astype(np.float32))
            del r, B
            log(tag, hi, "/", N)
        X.flush()
        del X
        os.replace(tmpf, OUT / f"ec_{tag}.npy")
        np.save(TMP / f"gap_{tag}.npy", np.concatenate(gaps))
        log(tag, "written", N, "rows x", len(nm))


def auc_within(feed_id, y, s):
    d = pl.DataFrame({"f": feed_id, "y": y.astype(np.int8), "s": s.astype(np.float64)})
    d = d.with_columns(pl.col("s").rank("average").over("f").alias("rk"))
    g = d.group_by("f").agg(P=pl.col("y").sum(), N=(1 - pl.col("y")).sum(), R=(pl.col("rk") * pl.col("y")).sum())
    g = g.filter((pl.col("P") > 0) & (pl.col("N") > 0))
    a = (g["R"] - g["P"] * (g["P"] + 1) / 2) / (g["P"] * g["N"])
    return float(a.mean())


def ndcg(feed_id, y, s, rng):
    """NDCG по ленте при ранжировании только по s (ничьи случайно); ленты без позитивов пропускаются."""
    o = np.lexsort((rng.random(len(s)), -s, feed_id))
    f, t = feed_id[o], y[o].astype(np.float64)
    st = np.r_[0, np.flatnonzero(f[1:] != f[:-1]) + 1]
    gid = np.repeat(np.arange(len(st)), np.diff(np.r_[st, len(f)]))
    rk = np.arange(len(f)) - st[gid]
    dcg = np.bincount(gid, t / np.log2(rk + 2))
    npos = np.bincount(gid, t).astype(int)
    idcg = np.array([np.sum(1 / np.log2(np.arange(k) + 2)) for k in range(int(npos.max()) + 1)])[npos]
    m = npos > 0
    return float((dcg[m] / idcg[m]).mean())


def probe():
    """val: дрейф f1..f5 к следующему показу другому (полный пул как E140 и окно), AUC внутри ленты флагов роста/падения."""
    PL = pool_valtest()
    path = SPL["b1_val"][0]
    feed = np.load(path / "feed.npy"); ml = np.load(path / "mlen.npy").astype(np.int64)
    item = np.load(path / "item.npy"); fa = np.load(path / "f.npy"); y = np.load(path / "target.npy")
    fts, fuid, fday = feed_meta("val", feed)
    fid = np.repeat(feed, ml)
    res = {}
    for win in (False, True):
        r = drift(PL, item, np.repeat(fts, ml), np.repeat(fuid, ml), fa, np.repeat(fday, ml), window=win)
        hn = r["nx"] >= 0
        fn = PL["f"][np.maximum(r["nx"], 0)]
        for k in range(5):
            d = np.where(hn, fn[:, k] - fa[:, k], 0.0)
            res[f"win{int(win)}_f{k + 1}"] = dict(cov=round(float(hn.mean()), 4), changed=round(float((d != 0).mean()), 4),
                                                   up=round(float((d > 0).mean()), 4),
                                                   auc_up=round(auc_within(fid, y, (d > 0).astype(float)), 4),
                                                   auc_down=round(auc_within(fid, y, (d < 0).astype(float)), 4),
                                                   auc_d=round(auc_within(fid, y, d), 4))
            log(f"win{int(win)} f{k + 1}", res[f"win{int(win)}_f{k + 1}"])
    TMP.mkdir(parents=True, exist_ok=True)
    (TMP / "probe.json").write_text(json.dumps(res, indent=1))


def check():
    nm = names()
    rng = np.random.default_rng(0)
    rep = {"names": nm}
    # покрытие и средние
    for tag in ("BM_train", "b1_val", "b1_test"):
        X = np.load(OUT / f"ec_{tag}.npy", mmap_mode="r")
        S = np.asarray(X[::7]).astype(np.float64)
        rep[f"mean_{tag}"] = dict(zip(nm, np.round(S.mean(0), 4).tolist()))
        rep[f"nz_{tag}"] = dict(zip(nm, np.round((S != 0).mean(0), 4).tolist()))
        g = np.load(TMP / f"gap_{tag}.npy")
        bins = [(0, 6), (6, 24), (24, 72), (72, 120), (120, 1e9)]
        rep[f"gap_{tag}"] = {"cov": round(float((~np.isnan(g)).mean()), 4),
                             **{f"{a}-{b}h": round(float(((g >= a) & (g < b)).mean()), 4) for a, b in bins},
                             "median_h": round(float(np.nanmedian(g)), 2)}
        log(tag, "mean", rep[f"mean_{tag}"]); log(tag, "nz", rep[f"nz_{tag}"]); log(tag, "gap", rep[f"gap_{tag}"])
    # сигнал на val
    path = SPL["b1_val"][0]
    feed = np.load(path / "feed.npy"); ml = np.load(path / "mlen.npy").astype(np.int64)
    fid = np.repeat(feed, ml); y = np.load(path / "target.npy"); item = np.load(path / "item.npy")
    X = np.load(OUT / "ec_b1_val.npy").astype(np.float64)
    tab = {}
    for j, c in enumerate(nm):
        tab[c] = dict(auc=round(auc_within(fid, y, X[:, j]), 4), ndcg=round(ndcg(fid, y, X[:, j], rng), 4),
                      ndcg_neg=round(ndcg(fid, y, -X[:, j], rng), 4))
    tab["_random"] = dict(auc=0.5, ndcg=round(ndcg(fid, y, np.zeros(len(y)), rng), 4))
    # E140 dn_up на тех же строках
    e = pl.read_parquet(R / "data/cache/E140/f5_val.parquet", columns=["feed_id", "item_id", "dn"])
    k = pl.DataFrame({"feed_id": fid, "item_id": item, "r": np.arange(len(fid))}).join(e, on=["feed_id", "item_id"], how="left").sort("r")
    dn = k["dn"].fill_nan(None).fill_null(0).to_numpy()
    tab["E140_dn_up"] = dict(auc=round(auc_within(fid, y, (dn > 0).astype(float)), 4), ndcg=round(ndcg(fid, y, (dn > 0).astype(float), rng), 4))
    tab["E140_cov"] = round(float(k["dn"].fill_nan(None).is_not_null().mean()), 4)
    rep["val_signal"] = tab
    for c, v in tab.items():
        log("val", c, v)
    # тот же сигнал на выборке train (что увидит сеть при обучении)
    path = SPL["BM_train"][0]
    feed = np.load(path / "feed.npy"); ml = np.load(path / "mlen.npy").astype(np.int64); grp = np.load(path / "group.npy")
    fo = np.r_[0, np.cumsum(ml)]
    Xt = np.load(OUT / "ec_BM_train.npy", mmap_mode="r"); yt = np.load(path / "target.npy", mmap_mode="r")
    for g in (0, 1):
        fs = np.flatnonzero(grp == g)
        fs = np.sort(rng.choice(fs, min(30000, len(fs)), replace=False))
        rows = np.concatenate([np.arange(fo[i], fo[i + 1]) for i in fs])
        fidt = np.repeat(feed[fs], ml[fs]); yy = np.asarray(yt[rows]); XX = np.asarray(Xt[rows]).astype(np.float64)
        rep[f"train_g{g}_auc"] = {c: round(auc_within(fidt, yy, XX[:, j]), 4) for j, c in enumerate(nm)}
        log(f"train group {g} auc", rep[f"train_g{g}_auc"])
    (TMP / "check.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "probe":
        probe()
    elif cmd == "build":
        build(sys.argv[2:])
    elif cmd == "check":
        check()
