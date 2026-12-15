"""E236: признаки рук пакета E213 (H32 и таблица совместных появлений E035/E213-а) для строк train, чтобы подать их во вход бустинга.

  python -I analysis/E236_pkg_feats.py feeds   # ленты train для признаков: hash%10==0 (обучение) ∪ hash%50==5 (отложенные)
  python -I analysis/E236_pkg_feats.py h32     # счётчики «другие идентичности держат объявление в истории» (train, val, test)
  python -I analysis/E236_pkg_feats.py cooc    # таблица варианта а E213 со скорингом лент train, вклад своего пользователя вычитается

Без утечки своего пользователя:
- cooc: последовательности варианта а — все ленты train пользователя; при скоринге ленты train вся последовательность её
  пользователя вычитается из пар и счётчиков N (механизм варианта б E213). Для val/test берутся готовые файлы
  runs/213_cooc2/a_{val,test}_{all,ev1}.parquet (тот же код; там своё прошлое в train не вычитается, оно причинно).
- h32: пул для val/test — истории всех лент val ∪ test (43 018 лент), как H32. Для строки train дня d пул — найденные
  случайные ленты train (post > 0.5) дней [d−3, d+4], прореженные до того же числа лент (43 018) порядком хеша.
  Своя идентичность (user_id, для 0 — лента) не считается.
Выход: data/cache/E236/{tr_lists,h32_train,h32_val,h32_test,cooc_train}.parquet
"""
import glob
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import duckdb
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
from E213_cooc import SHRINK, DECAY, block, compact, list_arrays  # noqa: E402

RAW = ROOT / "data" / "competition"
P = ROOT / "data" / "cache" / "portal"
E213 = ROOT / "data" / "cache" / "E213"
OUT = ROOT / "data" / "cache" / "E236"
OUT.mkdir(parents=True, exist_ok=True)
POOL_N = 14423 + 28595
THREADS = 6
SET = __import__("os").environ.get("E236_SET", "")  # "ft": найденные случайные ленты дообучения (ft_A_R ∪ ft_B_R)
SFX = f"_{SET}" if SET else ""
MEM = __import__("os").environ.get("E236_MEM", "40GB")  # предел памяти DuckDB в h32; при меньшей памяти машины — меньше (например, 16GB)
t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:5.0f}c]", *a, flush=True)


def day_expr(col="timestamp"):
    return ((pl.col(col).cast(pl.Int64) + 3 * 3600) // 86400).cast(pl.Int32)


def feeds():
    files = sorted(glob.glob(str(RAW / "train" / "impressions" / "part-*.parquet")))
    h = pl.col("feed_id").hash(seed=42)
    cond = (h % 10 == 0) | (h % 50 == 5)
    if SET == "ft":
        ids = pl.concat([pl.read_parquet(ROOT / f"runs/064_random_train/ft_{x}_R.parquet", columns=["feed_id"]) for x in "AB"]).unique()["feed_id"]
        cond = pl.col("feed_id").is_in(ids.cast(pl.Int32))
    if SET == "all":  # весь train (E241)
        cond = pl.lit(True)
    if SET == "s3":  # кэш сети 20% train ∪ ленты дообучения (data/cache/E064/s3)
        cond = pl.col("feed_id").is_in(pl.Series(np.load(ROOT / "data/cache/E064/s3/feed.npy")).cast(pl.Int32))
    d = (pl.scan_parquet(files).select("feed_id", "timestamp", "user_id", "item_id", "history__item_id", "history__event_type",
                                       "history__event_source").filter(cond).collect().sort("feed_id"))
    d = d.with_columns(day_expr().alias("day"))
    d.write_parquet(OUT / f"tr_lists{SFX}.parquet")
    log("лент", d.height, "строк", int(d["item_id"].list.len().sum()))


def h32():
    con = duckdb.connect()
    con.execute(f"SET threads=8; SET memory_limit='{MEM}'; SET preserve_insertion_order=false")
    con.execute(f"SET temp_directory='{OUT}/tmp'")
    files = str(RAW / "train" / "impressions" / "part-*.parquet")
    # найденные случайные ленты train
    sel = pl.read_parquet(ROOT / "runs/064_random_train/select2.parquet").with_columns(((pl.col("post2_A") + pl.col("post2_B")) / 2).alias("post"))
    rid = sel.filter(pl.col("post") > 0.5).select("feed_id")
    con.register("rid", rid.to_arrow())
    con.execute(f"""CREATE TABLE rf AS SELECT t.feed_id, ((t.timestamp::BIGINT + 10800) // 86400)::INT AS day,
            CASE WHEN user_id > 0 THEN user_id::BIGINT ELSE -t.feed_id::BIGINT END AS uid, hash(t.feed_id) AS hh,
            history__item_id AS hi, history__event_source AS hs, history__event_type AS ht
        FROM read_parquet('{files}') t JOIN rid USING (feed_id)""")
    log("случайных лент", con.execute("SELECT count(*), min(day), max(day) FROM rf").fetchall())
    con.execute("""CREATE TABLE rev AS SELECT feed_id, day, uid, hh, unnest(hi) AS item_id, unnest(hs) AS src, unnest(ht) AS typ FROM rf""")
    con.execute("DROP TABLE rf")
    tr = pl.read_parquet(OUT / f"tr_lists{SFX}.parquet", columns=["feed_id", "user_id", "day", "item_id"])
    tr = tr.with_columns(pl.when(pl.col("user_id") > 0).then(pl.col("user_id").cast(pl.Int64)).otherwise(-pl.col("feed_id").cast(pl.Int64)).alias("uid"))
    # пары (лента, объявление) без повторов; по кускам лент — тот же набор строк, но без пика памяти на всём train сразу
    rows = pl.concat([tr.slice(i, 200_000).select("feed_id", "uid", "day", "item_id").explode("item_id", empty_as_null=True).unique(["feed_id", "item_id"])
                      for i in range(0, tr.height, 200_000)])
    del tr
    con.register("rows_df", rows.to_arrow())
    con.execute("CREATE TABLE rows AS SELECT * FROM rows_df")
    days = sorted(rows["day"].unique().to_list())
    parts = []
    for d in days:
        # пул дня d: ленты [d-3, d+4], первые POOL_N по хешу
        con.execute(f"""CREATE OR REPLACE TABLE pf AS SELECT DISTINCT feed_id, hh FROM rev WHERE day BETWEEN {d - 3} AND {d + 4}""")
        npf = con.execute("SELECT count(*) FROM pf").fetchone()[0]
        con.execute(f"CREATE OR REPLACE TABLE pf2 AS SELECT feed_id FROM pf ORDER BY hh LIMIT {POOL_N}")
        con.execute("""CREATE OR REPLACE TABLE pr AS SELECT uid, item_id, max((src = 1)::INT) AS s1, max((typ = 1)::INT) AS t1, count(*) AS nev
                FROM rev JOIN pf2 USING (feed_id) GROUP BY 1, 2""")
        df = pl.from_arrow(con.sql(f"""SELECT r.feed_id, r.item_id, count(*) AS o_users, sum(p.s1) AS o_src1, sum(p.t1) AS o_typ1, sum(p.nev) AS o_nev
                FROM rows r JOIN pr p ON p.item_id = r.item_id AND p.uid <> r.uid WHERE r.day = {d} GROUP BY 1, 2""").to_arrow_table())
        parts.append(df)
        log("день", d, "лент в окне", npf, "в пуле", min(npf, POOL_N), "строк с сигналом", df.height)
    agg = pl.concat(parts)
    out = rows.select("feed_id", "item_id").join(agg, on=["feed_id", "item_id"], how="left").fill_null(0)
    out.write_parquet(OUT / f"h32_train{SFX}.parquet")
    log("train: доля строк с o_users>0", float((out["o_users"] > 0).mean()))
    if SET:
        return
    # val / test: пул всех лент val ∪ test
    con.execute(f"""CREATE OR REPLACE TABLE pev AS SELECT CASE WHEN user_id > 0 THEN user_id::BIGINT ELSE -feed_id::BIGINT END AS uid,
            unnest(history__item_id) AS item_id, unnest(history__event_source) AS src, unnest(history__event_type) AS typ
        FROM (SELECT * FROM '{P}/history_val.parquet' UNION ALL SELECT * FROM '{P}/history_test.parquet')""")
    con.execute("""CREATE OR REPLACE TABLE pr AS SELECT uid, item_id, max((src = 1)::INT) AS s1, max((typ = 1)::INT) AS t1, count(*) AS nev
            FROM pev GROUP BY 1, 2""")
    for sp in ("val", "test"):
        df = pl.from_arrow(con.sql(f"""WITH c AS (SELECT DISTINCT feed_id, item_id, CASE WHEN user_id > 0 THEN user_id::BIGINT ELSE -feed_id::BIGINT END AS uid
                    FROM '{P}/flat_{sp}.parquet'),
                a AS (SELECT c.feed_id, c.item_id, count(*) AS o_users, sum(p.s1) AS o_src1, sum(p.t1) AS o_typ1, sum(p.nev) AS o_nev
                    FROM c JOIN pr p ON p.item_id = c.item_id AND p.uid <> c.uid GROUP BY 1, 2)
            SELECT c.feed_id, c.item_id, a.o_users, a.o_src1, a.o_typ1, a.o_nev FROM c LEFT JOIN a USING (feed_id, item_id)""").to_arrow_table()).fill_null(0)
        df.write_parquet(OUT / f"h32_{sp}.parquet")
        log(sp, "доля строк с o_users>0", float((df["o_users"] > 0).mean()))


def cooc():
    tr_item = np.load(E213 / "tr_item.npy")
    tr_type = np.load(E213 / "tr_type.npy")
    flen = np.load(E213 / "tr_flen.npy")
    unf = np.load(E213 / "tr_unf.npy")
    foff = np.r_[0, np.cumsum(flen)]
    ufirst = np.r_[0, np.cumsum(unf)[:-1]]
    tr_start = foff[ufirst].astype(np.int64)
    tr_len = np.add.reduceat(flen, ufirst).astype(np.int64)
    n_tr = len(tr_len)
    files = sorted(glob.glob(str(RAW / "train" / "impressions" / "part-*.parquet")))
    uids = np.unique(pl.scan_parquet(files).select("user_id").filter(pl.col("user_id") > 0).collect()["user_id"].to_numpy())
    assert len(uids) == n_tr, (len(uids), n_tr)
    d = pl.read_parquet(OUT / f"tr_lists{SFX}.parquet", columns=["feed_id", "user_id", "item_id", "history__item_id", "history__event_type"])
    feed_ptr, cand = list_arrays(d, "item_id")
    hist_ptr, hist = list_arrays(d, "history__item_id")
    _, htype = list_arrays(d, "history__event_type")
    htype = htype.astype(np.int8)
    F, R = d.height, len(cand)
    u = d["user_id"].to_numpy()
    feed_pseq = np.where(u > 0, np.searchsorted(uids, np.maximum(u, 1)), -1).astype(np.int64)
    assert (uids[feed_pseq[u > 0]] == u[u > 0]).all()
    row_feed = np.repeat(np.arange(F, dtype=np.int32), np.diff(feed_ptr))
    mid = int(max(tr_item.max(), cand.max(), hist.max())) + 1
    all_u = np.union1d(np.unique(cand), np.unique(hist))
    all_u = all_u[all_u > 0]
    K = len(all_u)
    kid_map = np.full(mid, -1, np.int32)
    kid_map[all_u] = np.arange(K, dtype=np.int32)
    cand_kid = np.where(cand > 0, kid_map[np.maximum(cand, 0)], -1).astype(np.int32)
    hist_kid = np.where(hist > 0, kid_map[np.maximum(hist, 0)], -1).astype(np.int32)
    ok = cand_kid >= 0
    rorder = np.flatnonzero(ok)[np.argsort(cand_kid[ok], kind="stable")].astype(np.int64)
    crp = np.r_[0, np.cumsum(np.bincount(cand_kid[ok], minlength=K))].astype(np.int64)
    log("айтемов", K, "строк", R, "лент", F, "последовательностей", n_tr, "лент со своим пользователем", int((feed_pseq >= 0).sum()))
    need_seq = np.zeros(n_tr, bool)
    need_seq[feed_pseq[feed_pseq >= 0]] = True
    out = {"feed_id": np.repeat(d["feed_id"].to_numpy(), np.diff(feed_ptr)), "item_id": cand}
    window = 50
    powers = DECAY ** np.arange(512, dtype=np.float64)
    for tname, want in [("all", 0), ("ev1", 1)]:
        stamp = np.zeros(mid, np.int32)
        ev_kid, ev_pos, ev_seq = compact(tr_start, tr_len, tr_item, tr_type, want, kid_map, stamp, 0)
        del stamp
        T = float((tr_len > 0).sum())
        # отрезки событий своих последовательностей, внутри — по kid (для вычитания)
        m = need_seq[ev_seq]
        s2, k2, p2 = ev_seq[m], ev_kid[m], ev_pos[m]
        o = np.lexsort((k2, s2))
        pk, pp = k2[o].copy(), p2[o].copy()
        pseg_ptr = np.searchsorted(s2[o], np.arange(n_tr + 1)).astype(np.int64)
        del s2, k2, p2, o, m
        N = np.bincount(ev_kid, minlength=K).astype(np.int32)
        occ = np.argsort(ev_kid, kind="stable").astype(np.int64)
        occ_ptr = np.r_[0, np.cumsum(N.astype(np.int64))]
        log(tname, "событий на нужных айтемах", len(ev_kid), "своих для вычитания", len(pk))
        cmax = np.full(R, np.nan, np.float32)
        csum = np.full(R, np.nan, np.float32)
        pmax = np.full(R, np.nan, np.float32)
        links = np.zeros(R, np.int16)
        wgt = np.diff(occ_ptr) * (2 * window) + np.diff(crp) * 200
        cw = np.r_[0, np.cumsum(wgt)]
        edges = np.unique(np.r_[0, np.searchsorted(cw, np.linspace(0, cw[-1], 3000)), K])
        logT = float(np.log(T))
        done = [0]

        def run(i):
            block(int(edges[i]), int(edges[i + 1]), K, occ_ptr, occ, ev_kid, ev_pos, ev_seq, window, False,
                  crp, rorder, row_feed, hist_ptr, hist_kid, htype, want, N, logT, SHRINK, powers,
                  feed_pseq, pseg_ptr, pk, pp, cmax, csum, pmax, links)
            done[0] += 1
            if done[0] % 300 == 0:
                log(tname, "блоков", done[0], "из", len(edges) - 1)

        with ThreadPoolExecutor(THREADS) as ex:
            list(ex.map(run, range(len(edges) - 1)))
        out.update({f"{tname}_cmax": cmax, f"{tname}_csum": csum, f"{tname}_pmax": pmax, f"{tname}_links": links})
        log(tname, "известных", float(np.mean(~np.isnan(cmax))), "связанных", float(np.mean(links > 0)))
        del ev_kid, ev_pos, ev_seq, occ, N, pk, pp
    pl.DataFrame(out).write_parquet(OUT / f"cooc_train{SFX}.parquet")
    log("готово")


if __name__ == "__main__":
    {"feeds": feeds, "h32": h32, "cooc": cooc}[sys.argv[1]]()
