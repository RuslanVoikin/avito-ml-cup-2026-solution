"""E132 (H32): пакет признаков «что ДРУГИЕ пользователи сделали с этим объявлением в том же сплите» поверх WA (CPU).

Источник: истории всех лент того же сплита (val для val, test для test), события своего пользователя исключены
(идентичность: user_id, для user_id = 0 — сама лента). У 99.8% пользователей в сплите одна лента, поэтому время события
известно только сверху (≤ времени ленты-носителя ts1); его близость — номер события в истории (0 = последнее).

Признаки строки (лента f, время t, пользователь u, объявление i) по парам (u' ≠ u, i):
  o_users, o_src1, o_src0, o_srcx (источники 2-9), o_typ1, o_nev (все события), o_fresh (Σ 0.9^номер),
  o_after / o_before (ts1 > t / ≤ t), o_after_src1, o_w6 (Σ exp(−|ts1−t|/6 ч)), o_w6_src1, o_win24 (|ts1−t| < 24 ч),
  o_af (Σ по ts1 > t: 0.9^номер · exp(−(ts1−t)/6 ч) — «скорее всего после показа»),
  c_same (показы объявления в других лентах сплита), o_per_show; счётчики по всему сплиту делятся на (лент сплита / лент val);
  z и ранг внутри ленты для log1p(o_users), log1p(o_src1), o_w6, o_fresh.

  python -I pipeline/E132_others.py build valx testx   # data/cache/E132/pack_{valx,testx}.parquet (пул историй val ∪ test)
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "pipeline")]
from lab import ndcg_per_feed  # noqa: E402

ld = lambda n, f: (lambda s: (s.loader.exec_module(m := importlib.util.module_from_spec(s)), m)[1])(importlib.util.spec_from_file_location(n, ROOT / f))  # noqa: E731
C = ROOT / "data" / "cache" / "E132"
P = ROOT / "data" / "cache" / "portal"
OUT = ROOT / "runs" / "132_others"
WA = ROOT / "runs" / "124_wide_blend" / "WA_all"
NFEED = {"val": 14423, "test": 28595}
CNT = ["o_users", "o_src1", "o_src0", "o_srcx", "o_typ1", "o_nev", "o_fresh", "c_same"]
TIME = ["o_after", "o_before", "o_after_src1", "o_w6", "o_w6_src1", "o_win24", "o_af"]
ZR = ["o_users", "o_src1", "o_w6", "o_fresh"]


def build(split):
    """split = val | test | valx | testx (x: источник — истории val ∪ test, один пул для обоих сплитов; для test val — прошлое)."""
    src = f"(SELECT * FROM '{P}/history_val.parquet' UNION ALL SELECT * FROM '{P}/history_test.parquet')" if split in ("valx", "testx") else f"'{P}/history_{split}.parquet'"
    cs_split = split.rstrip("x")
    C.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("SET threads=5; SET memory_limit='5GB'; SET preserve_insertion_order=false")
    con.execute(f"SET temp_directory='{C}/tmp'")
    # события историй сплита с номером события (0 = последнее)
    con.execute(f"""CREATE TABLE ev AS SELECT CASE WHEN user_id > 0 THEN user_id::BIGINT ELSE -feed_id::BIGINT END AS uid, timestamp AS ts1,
            unnest(history__item_id) AS item_id, unnest(history__event_source) AS src, unnest(history__event_type) AS typ,
            unnest(generate_series(0, len(history__item_id) - 1)) AS k FROM {src}""")
    con.execute("""CREATE TABLE pr AS SELECT uid, item_id, min(ts1) AS ts1, min(k) AS k, max((src = 1)::INT) AS s1, max((src = 0)::INT) AS s0,
            max((src >= 2)::INT) AS sx, max((typ = 1)::INT) AS t1, count(*) AS nev FROM ev GROUP BY 1, 2""")
    print(split, "pairs", con.execute("SELECT count(*), count(DISTINCT item_id) FROM pr").fetchall(), flush=True)
    con.execute(f"""CREATE TABLE c AS SELECT DISTINCT feed_id, timestamp AS t, CASE WHEN user_id > 0 THEN user_id::BIGINT ELSE -feed_id::BIGINT END AS uid,
            item_id FROM '{P}/flat_{cs_split}.parquet'""")
    con.execute(f"""CREATE TABLE cs AS SELECT c.feed_id, c.item_id, count(*) AS c_same FROM c JOIN c c2 ON c2.item_id = c.item_id AND c2.uid <> c.uid
            GROUP BY 1, 2""")
    con.execute("""CREATE TABLE ag AS SELECT c.feed_id, c.item_id, count(*) AS o_users, sum(p.s1) AS o_src1, sum(p.s0) AS o_src0, sum(p.sx) AS o_srcx,
            sum(p.t1) AS o_typ1, sum(p.nev) AS o_nev, sum(pow(0.9, p.k)) AS o_fresh,
            sum((p.ts1 > c.t)::INT) AS o_after, sum((p.ts1 <= c.t)::INT) AS o_before, sum(((p.ts1 > c.t) AND p.s1 = 1)::INT) AS o_after_src1,
            sum(exp(-abs(p.ts1 - c.t) / 21600.0)) AS o_w6, sum(exp(-abs(p.ts1 - c.t) / 21600.0) * p.s1) AS o_w6_src1,
            sum((abs(p.ts1 - c.t) < 86400)::INT) AS o_win24,
            sum(CASE WHEN p.ts1 > c.t THEN pow(0.9, p.k) * exp(-(p.ts1 - c.t) / 21600.0) ELSE 0 END) AS o_af
        FROM c JOIN pr p ON p.item_id = c.item_id AND p.uid <> c.uid GROUP BY 1, 2""")
    df = con.sql("""SELECT c.feed_id, c.item_id, ag.* EXCLUDE (feed_id, item_id), cs.c_same FROM c LEFT JOIN ag USING (feed_id, item_id)
            LEFT JOIN cs USING (feed_id, item_id)""").to_arrow_table()
    df = pl.from_arrow(df).fill_null(0)
    k = (NFEED["val"] + NFEED["test"] if split in ("valx", "testx") else NFEED[split]) / NFEED["val"]
    df = df.with_columns([(pl.col(n).cast(pl.Float64) / k).alias(n) for n in CNT + ["o_after", "o_before", "o_after_src1"]])
    df = df.with_columns((pl.col("o_users") / (1 + pl.col("c_same"))).alias("o_per_show"))
    df = df.sort("feed_id", "item_id").with_columns(
        [((pl.col(n).log1p() - pl.col(n).log1p().mean().over("feed_id")) / pl.col(n).log1p().std().over("feed_id")).fill_nan(0).fill_null(0)
         .alias(f"z_{n}") for n in ZR]
        + [((pl.col(n).rank("average") - 1).over("feed_id") / (pl.len() - 1).clip(1).over("feed_id")).alias(f"r_{n}") for n in ZR])
    df.write_parquet(C / f"pack_{split}.parquet")
    print(split, "written", df.shape, flush=True)




if __name__ == "__main__":
    assert sys.argv[1] == "build"
    for sp in sys.argv[2:] or ("valx", "testx"):
        build(sp)
