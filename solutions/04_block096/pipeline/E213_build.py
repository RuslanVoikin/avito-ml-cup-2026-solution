"""E213 (H118), шаг 1. Последовательности для пересборки таблицы совместных появлений E035.

  python -I pipeline/E213_build.py

data/cache/E213/:
  tr_item.npy, tr_type.npy — истории всех лент train с user_id > 0, ленты упорядочены (user_id, timestamp убыв., feed_id убыв.);
  tr_flen.npy — длина истории каждой ленты в этом порядке; tr_unf.npy — число лент на пользователя (в том же порядке).
  Последняя лента пользователя = первая в его группе (реплика E035), все ленты = вся группа (вариант а).
  pool_item.npy, pool_type.npy, pool_len.npy — истории лент val ∪ test, склеенные по идентичности (user_id, для
  user_id = 0 — сама лента), внутри идентичности ленты от поздней к ранней; pool_key.npy — ключ идентичности.
  {val,test}_lists.parquet — feed_id, timestamp, user_id, key, item_id, category_id, history (по feed_id).
"""

import glob
import time
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "competition"
OUT = ROOT / "data" / "cache" / "E213"
OUT.mkdir(parents=True, exist_ok=True)
t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:5.0f}c]", *a, flush=True)


def list_arrays(d, col, dtype):
    lens = d[col].list.len().fill_null(0).to_numpy().astype(np.int64)
    vals = d.select(pl.col(col).list.explode(keep_nulls=False, empty_as_null=False))[col].fill_null(0).to_numpy()
    assert len(vals) == lens.sum(), (len(vals), lens.sum())
    return lens, vals.astype(dtype)


@njit
def gather(order, off, src, total):
    out = np.empty(total, src.dtype)
    p = 0
    for f in order:
        n = off[f + 1] - off[f]
        out[p : p + n] = src[off[f] : off[f + 1]]
        p += n
    return out


def grouped(meta, lens, items, types, key_col):
    """Ленты -> порядок (ключ, время убыв.), склейка историй; возвращает массивы и длины лент/групп в этом порядке."""
    order = np.lexsort((-meta["feed_id"].to_numpy(), -meta["timestamp"].to_numpy(), meta[key_col].to_numpy()))
    off = np.r_[0, np.cumsum(lens)]
    flen = lens[order]
    tot = int(flen.sum())
    it = gather(order, off, items, tot)
    ty = gather(order, off, types, tot)
    keys = meta[key_col].to_numpy()[order]
    st = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1, len(keys)]
    return it, ty, flen, np.diff(st), keys[st[:-1]]


def main():
    files = sorted(glob.glob(str(RAW / "train" / "impressions" / "part-*.parquet")))
    metas, L, I, T = [], [], [], []
    for i, f in enumerate(files):
        d = pl.read_parquet(f, columns=["feed_id", "timestamp", "user_id", "history__item_id", "history__event_type"]).filter(pl.col("user_id") > 0)
        ln, it = list_arrays(d, "history__item_id", np.int32)
        ln2, ty = list_arrays(d, "history__event_type", np.int8)
        assert (ln == ln2).all()
        metas.append(d.select("feed_id", "timestamp", "user_id"))
        L.append(ln)
        I.append(it)
        T.append(ty)
        if i % 100 == 0:
            log("train", i)
    meta = pl.concat(metas)
    lens, items, types = np.concatenate(L), np.concatenate(I), np.concatenate(T)
    del L, I, T
    log("train лент", meta.height, "событий", len(items))
    it, ty, flen, unf, _ = grouped(meta, lens, items, types, "user_id")
    del items, types
    np.save(OUT / "tr_item.npy", it)
    np.save(OUT / "tr_type.npy", ty)
    np.save(OUT / "tr_flen.npy", flen)
    np.save(OUT / "tr_unf.npy", unf)
    log("пользователей", len(unf), "лент на пользователя >1:", float(np.mean(unf > 1)), "событий", len(it))
    del it, ty

    lists = []
    for sp in ["val", "test"]:
        fs = sorted(glob.glob(str(RAW / sp / "impressions" / "part-*.parquet")))
        d = (
            pl.scan_parquet(fs)
            .select("feed_id", "timestamp", "user_id", "item_id", "category_id", "history__item_id", "history__event_type")
            .collect()
            .sort("feed_id")
            .with_columns(pl.when(pl.col("user_id") > 0).then(pl.col("user_id").cast(pl.Int64)).otherwise(-pl.col("feed_id").cast(pl.Int64)).alias("key"))
        )
        d.write_parquet(OUT / f"{sp}_lists.parquet")
        lists.append(d.select("feed_id", "timestamp", "key", "history__item_id", "history__event_type"))
        log(sp, d.height)
    p = pl.concat(lists)
    ln, itp = list_arrays(p, "history__item_id", np.int32)
    _, typ = list_arrays(p, "history__event_type", np.int8)
    it, ty, flen, gl, keys = grouped(p, ln, itp, typ, "key")
    glen = np.add.reduceat(flen, np.r_[0, np.cumsum(gl)[:-1]]) if len(gl) else gl
    np.save(OUT / "pool_item.npy", it)
    np.save(OUT / "pool_type.npy", ty)
    np.save(OUT / "pool_len.npy", glen.astype(np.int64))
    np.save(OUT / "pool_key.npy", keys.astype(np.int64))
    log("пул: идентичностей", len(keys), "событий", len(it), "с >1 лентой", int((gl > 1).sum()))


if __name__ == "__main__":
    main()
