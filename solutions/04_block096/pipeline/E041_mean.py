"""E041: среднее скоров двух seed (не рангов, см. грабли E027) по val и, если есть, test.  python -I pipeline/E041_mean.py OUT RUN1 RUN2"""
import sys
from pathlib import Path

import polars as pl

out, runs = Path(sys.argv[1]), sys.argv[2:]
out.mkdir(exist_ok=True)
for name in ("val_pred.parquet", "test_pred.parquet"):
    if not all((Path(r) / name).exists() for r in runs):
        continue
    d = pl.concat([pl.read_parquet(Path(r) / name) for r in runs])
    d = d.group_by(["feed_id", "item_id"]).agg(pl.col("score").cast(pl.Float64).mean().cast(pl.Float32)).sort(["feed_id", "item_id"])
    d.write_parquet(out / name)
    print(name, d.shape, "NaN", d["score"].is_nan().sum())
