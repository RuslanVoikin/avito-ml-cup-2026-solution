#! /usr/bin/env python3
"""Табличные эвристики по строкам кэшей стенда NextRec: data/cache/HEUR/pack_<кэш>.npy [строк, 14] float32 (признак pack в data.py).
Столбцы: cooc all/ev1 (cmax, csum, pmax, links), H32 (o_users, o_src1, o_typ1, o_nev), COEC объявления по train, log показов.
Для строк train COEC считается без собственного показа.

    python nextrec_bench/build_pack.py [b1_full_train BM_train b1_val b1_test]   # без аргументов — все

Входы: runs/213_cooc2/a_{val,test}_{all,ev1}.parquet (pipeline/E213_cooc.py), data/cache/portal/pos_curve.parquet
(pipeline/portal_build.py), data/cache/E236/{cooc,h32}_train_all.parquet и h32_{val,test}.parquet (analysis/E236_pkg_feats.py), показы data/competition/train/impressions. DuckDB: 12 потоков, до 22 ГБ памяти."""
import numpy as np, duckdb, sys, time, pyarrow as pa
from pathlib import Path
R = str(Path(__file__).resolve().parents[1]); C = f"{R}/data/competition"; OUT = f"{R}/data/cache/HEUR"
COLS = ["all_cmax", "all_csum", "all_pmax", "all_links", "ev1_cmax", "ev1_csum", "ev1_pmax", "ev1_links", "o_users", "o_src1", "o_typ1", "o_nev", "coec", "it_n"]
t0 = time.time()
Path(OUT).mkdir(parents=True, exist_ok=True)
con = duckdb.connect(f"{OUT}/pack_tmp.duckdb"); con.execute("SET threads=12; SET memory_limit='22GB'; SET preserve_insertion_order=false")
con.execute(f"CREATE OR REPLACE TABLE pc AS SELECT p, pos/n AS ctr FROM '{R}/data/cache/portal/pos_curve.parquet'")
if not con.execute("select count(*) from information_schema.tables where table_name='itm'").fetchone()[0]:
    con.execute(f"""CREATE TABLE itm AS WITH x AS (SELECT unnest(item_id) item_id, unnest(target) t, unnest(pos) p FROM '{C}/train/impressions/*.parquet')
        SELECT x.item_id, count(*) n, sum(t)::DOUBLE c, sum(pc.ctr) e FROM x JOIN pc ON pc.p = x.p GROUP BY 1""")
print("items", con.execute("select count(*), sum(c), sum(e) from itm").fetchall(), round(time.time() - t0), flush=True)
CH = 40_000_000  # строк за один запрос: весь train (247 млн) не помещается в память одной таблицей
def keys(path):
    feed = np.load(f"{path}/feed.npy"); mlen = np.load(f"{path}/mlen.npy").astype(np.int64); item = np.load(f"{path}/item.npy", mmap_mode="r")
    return np.repeat(feed, mlen).astype(np.int32), item
SPL = {"b1_full_train": (f"{R}/data/cache/b1_full/train", "train"), "BM_train": (f"{R}/data/cache/BM/train", "train"), "b1_val": (f"{R}/data/cache/b1/val", "val"), "b1_test": (f"{R}/data/cache/b1/test", "test")}
for tag, (path, split) in SPL.items():
    if len(sys.argv) > 1 and tag not in sys.argv[1:]: continue
    fd, it = keys(path); N = len(it); X = np.lib.format.open_memmap(f"{OUT}/pack_{tag}.npy", "w+", np.float32, (N, len(COLS)))
    for lo in range(0, N, CH):
        hi = min(lo + CH, N); n = hi - lo
        k = pa.table({"rid": np.arange(n, dtype=np.int64), "feed_id": fd[lo:hi], "item_id": np.asarray(it[lo:hi]).astype(np.int32)}); con.register("k", k)
        if split == "train":
            cooc = f"(SELECT * FROM '{R}/data/cache/E236/cooc_train_all.parquet' WHERE feed_id IN (SELECT DISTINCT feed_id FROM k))"
            h32 = f"(SELECT * FROM '{R}/data/cache/E236/h32_train_all.parquet' WHERE feed_id IN (SELECT DISTINCT feed_id FROM k))"
            own = f"""(SELECT feed_id, unnest(item_id) item_id, unnest(target) t, unnest(pos) p FROM '{C}/train/impressions/*.parquet'
                       WHERE feed_id IN (SELECT DISTINCT feed_id FROM k))"""
            q = f"""SELECT DISTINCT ON (k.rid) k.rid, c.all_cmax, c.all_csum, c.all_pmax, c.all_links, c.ev1_cmax, c.ev1_csum, c.ev1_pmax, c.ev1_links,
                      h.o_users::DOUBLE o_users, h.o_src1::DOUBLE o_src1, h.o_typ1::DOUBLE o_typ1, h.o_nev::DOUBLE o_nev,
                      (coalesce(i.c,0) - coalesce(o.t,0) + 1.0) / (greatest(coalesce(i.e,0) - coalesce(pc.ctr,0), 0) + 60.0) coec,
                      ln(greatest(coalesce(i.n,1) - 1, 0) + 1.0) it_n
                    FROM k LEFT JOIN {cooc} c USING (feed_id, item_id) LEFT JOIN {h32} h USING (feed_id, item_id)
                    LEFT JOIN itm i USING (item_id) LEFT JOIN {own} o USING (feed_id, item_id) LEFT JOIN pc ON pc.p = o.p"""
        else:
            a, e = f"'{R}/runs/213_cooc2/a_{split}_all.parquet'", f"'{R}/runs/213_cooc2/a_{split}_ev1.parquet'"
            q = f"""SELECT DISTINCT ON (k.rid) k.rid, a.cmax all_cmax, a.csum all_csum, a.pmax all_pmax, a.links all_links, e.cmax ev1_cmax, e.csum ev1_csum, e.pmax ev1_pmax, e.links ev1_links,
                      h.o_users::DOUBLE o_users, h.o_src1::DOUBLE o_src1, h.o_typ1::DOUBLE o_typ1, h.o_nev::DOUBLE o_nev,
                      (coalesce(i.c,0) + 1.0) / (coalesce(i.e,0) + 60.0) coec, ln(coalesce(i.n,0) + 1.0) it_n
                    FROM k LEFT JOIN {a} a USING (feed_id, item_id) LEFT JOIN {e} e USING (feed_id, item_id)
                    LEFT JOIN '{R}/data/cache/E236/h32_{split}.parquet' h USING (feed_id, item_id) LEFT JOIN itm i USING (item_id)"""
        T = con.sql(q).to_arrow_table(); assert T.num_rows == n, (T.num_rows, n)
        rid = T["rid"].to_numpy(); B = np.zeros((n, len(COLS)), np.float32)
        for j, c in enumerate(COLS): B[rid, j] = np.nan_to_num(T[c].to_numpy(zero_copy_only=False).astype(np.float64), nan=0.0)
        for j in (1, 3, 5, 7, 8, 9, 10, 11): B[:, j] = np.log1p(np.maximum(B[:, j], 0))
        X[lo:hi] = B; con.unregister("k"); del T, B, k
        print(tag, hi, N, round(time.time() - t0), flush=True)
    X.flush(); S = X[::7]
    print(tag, N, round(time.time() - t0), "\n  mean", np.round(S.mean(0), 3), "\n  nz  ", np.round((S != 0).mean(0), 3), flush=True)
