"""E179 (H84-B): ко-ретривал — «X попадает в кандидаты тем, у кого h в свежей истории» по лентам train.

Связь (h, X) — пользователи train, у которых h среди KV (по умолчанию 16; env E179_KV, своя лента E179_KU) свежих событий истории ленты и X среди кандидатов той же ленты.
Это след отбора кандидатов продом (i2i / поведенческие связи Авито), а не меток. Пользователи val ∪ test (user_id > 0)
из пула исключены (без своего прошлого и будущего). Идентичность: user_id, для user_id = 0 — лента.

build: data/cache/E179/{pairs_b*.parquet, nh_b*, nx_b*} -> {nhx.parquet, nh.parquet, nx.parquet}
feat:  признаки строк val/test: cr_n = Σ_h n(h,X), cr_pmi = max_h log(n(h,X)·N/(n_h·n_X)), cr_k = число h с n ≥ 2,
       cr_w = Σ_h 0.9^j·n(h,X)/sqrt(n_h) (по свежим событиям), c_hx — косинус X с h*, где достигнут максимум pmi.

  python -I pipeline/E179_coret.py build
  python -I pipeline/E179_coret.py feat
"""
import sys
import time
from pathlib import Path

import os

import duckdb

ROOT = Path(__file__).resolve().parents[1]
KV = int(os.environ.get("E179_KV", "16"))   # окно истории другого пользователя train
KU = int(os.environ.get("E179_KU", "16"))   # окно истории своей ленты
C = ROOT / "data" / "cache" / ("E179" if (KV, KU) == (16, 16) else f"E179_v{KV}_u{KU}")
P = ROOT / "data" / "cache" / "portal"
TR = ROOT / "data" / "competition" / "train" / "impressions"


def con_():
    con = duckdb.connect()
    con.execute("SET threads=5; SET memory_limit='12GB'; SET preserve_insertion_order=false")
    (C / "tmp").mkdir(parents=True, exist_ok=True)
    con.execute(f"SET temp_directory='{C}/tmp'")
    return con


def build(nb=None):
    C.mkdir(parents=True, exist_ok=True)
    con = con_()
    vt = f"read_parquet(['{ROOT}/data/competition/val/impressions/*.parquet', '{ROOT}/data/competition/test/impressions/*.parquet'])"
    con.execute(f"CREATE TABLE hs AS SELECT DISTINCT unnest(list_slice(history__item_id, 1, {KU})) AS h FROM {vt}")
    con.execute(f"CREATE TABLE xs AS SELECT DISTINCT unnest(item_id) AS x FROM {vt}")
    con.execute(f"CREATE TABLE us AS SELECT DISTINCT user_id AS uid FROM {vt} WHERE user_id > 0")
    print("Hset", con.execute("SELECT count(*) FROM hs").fetchone(), "Xset", con.execute("SELECT count(*) FROM xs").fetchone(),
          "users", con.execute("SELECT count(*) FROM us").fetchone(), flush=True)
    files = sorted(TR.glob("part-*.parquet"))
    t0 = time.time()
    nbatch = (len(files) + 63) // 64 if nb is None else nb
    for b in range(nbatch):
        fl = "[" + ",".join(f"'{f}'" for f in files[b * 64:(b + 1) * 64]) + "]"
        con.execute(f"""CREATE OR REPLACE TEMP TABLE f AS SELECT feed_id,
                CASE WHEN user_id > 0 THEN user_id::BIGINT ELSE -feed_id::BIGINT END AS uid,
                list_slice(history__item_id, 1, {KV}) AS hh, item_id AS xx
            FROM read_parquet({fl}) WHERE user_id <= 0 OR user_id NOT IN (SELECT uid FROM us)""")
        con.execute("CREATE OR REPLACE TEMP TABLE fh AS SELECT DISTINCT feed_id, uid, h FROM (SELECT feed_id, uid, unnest(hh) AS h FROM f) SEMI JOIN hs USING (h)")
        con.execute("CREATE OR REPLACE TEMP TABLE fx AS SELECT DISTINCT feed_id, uid, x FROM (SELECT feed_id, uid, unnest(xx) AS x FROM f) SEMI JOIN xs USING (x)")
        con.execute(f"COPY (SELECT DISTINCT fh.uid, h, x FROM fh JOIN fx USING (feed_id)) TO '{C}/pairs_b{b}.parquet' (FORMAT parquet)")
        con.execute(f"COPY (SELECT DISTINCT uid, h FROM fh) TO '{C}/nh_b{b}.parquet' (FORMAT parquet)")
        con.execute(f"COPY (SELECT DISTINCT uid, x FROM fx) TO '{C}/nx_b{b}.parquet' (FORMAT parquet)")
        con.execute(f"COPY (SELECT DISTINCT uid FROM f) TO '{C}/nu_b{b}.parquet' (FORMAT parquet)")
        n = con.execute(f"SELECT count(*) FROM '{C}/pairs_b{b}.parquet'").fetchone()[0]
        print("batch", b, "pairs", n, round(time.time() - t0), "s", flush=True)
    if nb is not None:
        return
    con.execute(f"COPY (SELECT h, x, count(DISTINCT uid)::INT AS n FROM '{C}/pairs_b*.parquet' GROUP BY 1, 2) TO '{C}/nhx.parquet' (FORMAT parquet)")
    con.execute(f"COPY (SELECT h, count(DISTINCT uid)::INT AS n_h FROM '{C}/nh_b*.parquet' GROUP BY 1) TO '{C}/nh.parquet' (FORMAT parquet)")
    con.execute(f"COPY (SELECT x, count(DISTINCT uid)::INT AS n_x FROM '{C}/nx_b*.parquet' GROUP BY 1) TO '{C}/nx.parquet' (FORMAT parquet)")
    con.execute(f"COPY (SELECT count(DISTINCT uid) AS N FROM '{C}/nu_b*.parquet') TO '{C}/nu.parquet' (FORMAT parquet)")
    print("nhx", con.execute(f"SELECT count(*), sum(n), max(n) FROM '{C}/nhx.parquet'").fetchone(), round(time.time() - t0), "s", flush=True)


def feat():
    con = con_()
    N = con.execute(f"SELECT N FROM '{C}/nu.parquet'").fetchone()[0]
    for sp in ("val", "test"):
        con.execute(f"""COPY (WITH hv AS (SELECT feed_id, user_id, unnest(list_slice(history__item_id, 1, {KU})) AS h,
                    unnest(range(0, least(len(history__item_id), {KU}))) AS j FROM read_parquet('{ROOT}/data/competition/{sp}/impressions/*.parquet')),
                cx AS (SELECT feed_id, unnest(item_id) AS x FROM read_parquet('{ROOT}/data/competition/{sp}/impressions/*.parquet')),
                m AS (SELECT cx.feed_id, cx.x, hv.h, hv.j, nhx.n, nh.n_h, nx.n_x,
                        ln(nhx.n * {N}::DOUBLE / (nh.n_h::DOUBLE * nx.n_x)) AS pmi
                      FROM cx JOIN hv USING (feed_id) JOIN '{C}/nhx.parquet' nhx ON nhx.h = hv.h AND nhx.x = cx.x
                      JOIN '{C}/nh.parquet' nh ON nh.h = hv.h JOIN '{C}/nx.parquet' nx ON nx.x = cx.x)
            SELECT feed_id, x AS item_id, sum(n)::INT AS cr_n, max(pmi) AS cr_pmi, sum((n >= 2)::INT)::INT AS cr_k,
                   sum(pow(0.9, j) * n / sqrt(n_h)) AS cr_w, arg_max(h, pmi) AS h_star, arg_max(j, pmi) AS j_star
            FROM m GROUP BY 1, 2) TO '{C}/feat_{sp}.parquet' (FORMAT parquet)""")
        print(sp, con.execute(f"SELECT count(*), avg(cr_n), avg(cr_k) FROM '{C}/feat_{sp}.parquet'").fetchone(), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(int(sys.argv[2]) if len(sys.argv) > 2 else None)
    else:
        feat()
