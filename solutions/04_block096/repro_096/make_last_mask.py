#! /usr/bin/env python3
"""Маски последних лент пользователя для val и test: data/cache/{val,test}_last_mask.parquet (их читает bench/core.build_base).

  uid0          — лента без пользователя (user_id = 0)
  keep_uid0     — последняя по времени лента своего пользователя, либо лента без пользователя
  keep_no_uid0  — последняя лента своего пользователя, и пользователь известен
Вход: data/cache/portal/feeds_{val,test}.parquet (pipeline/portal_build.py). Готовый файл не перезаписывается, а сверяется.

    python -I repro_096/make_last_mask.py
"""
from pathlib import Path

import polars as pl

C = Path(__file__).resolve().parents[1] / "data/cache"
for split in ("val", "test"):
    f = pl.read_parquet(C / f"portal/feeds_{split}.parquet", columns=["feed_id", "user_id", "ts"])
    last, u0 = pl.col("ts") == pl.col("ts").max().over("user_id"), pl.col("user_id") == 0
    m = f.select(pl.col("feed_id").cast(pl.Int32), pl.col("user_id").cast(pl.Int32), u0.alias("uid0"), (last | u0).alias("keep_uid0"),
                 (last & ~u0).alias("keep_no_uid0")).sort("feed_id")
    out = C / f"{split}_last_mask.parquet"
    if out.exists():
        old = pl.read_parquet(out).select(m.columns).sort("feed_id")
        print(split, "файл уже есть; совпадает с пересчётом:", old.equals(m))
    else:
        m.write_parquet(out)
        print(split, "записан", out, m.shape)
