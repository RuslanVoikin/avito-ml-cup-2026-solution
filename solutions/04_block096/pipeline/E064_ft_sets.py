"""E064, шаг 4б: дообучение E046 на найденных лентах. Списки runs/064_random_train/ft_{A,B}_{R,O}.parquet (feed_id, w), все ленты есть в кэше s3.
R — верхние 100 000 по апостериорной половины h среди подходящих лент train (n >= 10, D не вырожден, позитив и негатив, не h250 == 1), вес post.
O — 100 000 случайных лент добавки O шага 3, веса — те же значения post R в случайном порядке.

  python -I pipeline/E064_ft_sets.py
"""
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "064_random_train"
B = pl.DataFrame({"feed_id": np.load(ROOT / "data/cache/b1_full/train/feed.npy"), "h250": np.load(ROOT / "data/cache/b1_full/train/h250.npy")})
s = pl.read_parquet(OUT / "select.parquet").join(B, on="feed_id", how="left")
e = s.filter((pl.col("n") >= 10) & (pl.col("npos") >= 1) & (pl.col("npos") < pl.col("n")) & pl.col("post_A_nolab").is_not_null() & (pl.col("h250") != 1))
in_s3 = set(np.load(ROOT / "data/cache/E064/s3/feed.npy").tolist())
O = pl.read_parquet(OUT / "step3_A_O1.parquet").join(B, on="feed_id").filter(pl.col("h250") % 5 != 0).select("feed_id")
for h in "AB":
    R = e.sort(f"post_{h}_nolab", descending=True).head(100_000)
    assert all(f in in_s3 for f in R["feed_id"].to_list())
    post = R[f"post_{h}_nolab"].to_numpy()
    R.select("feed_id", pl.Series("w", post)).write_parquet(OUT / f"ft_{h}_R.parquet")
    O.with_columns(pl.Series("w", np.random.default_rng(4).permutation(post)[: O.height])).write_parquet(OUT / f"ft_{h}_O.parquet")
    print(h, "R апостериорная", round(post.mean(), 3), "O лент", O.height)
