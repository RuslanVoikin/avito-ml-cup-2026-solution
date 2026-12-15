"""E064, шаг 3: списки лент для L2 на 20% train + добавка. Пишет runs/064_random_train/step3_{A,B}_{R,O}{1,3}.parquet (feed_id, w).

  python -I pipeline/E064_step3_sets.py

База — ленты h250 % 5 == 0 с весом 1 (как E041). Добавка — 100 000 лент вне базы и вне отложенных h250 == 1 (n >= 10, D не вырожден,
есть позитив и негатив): R — верхние по апостериорной вероятности половины h, вес m·post; O — случайные ленты, веса — те же значения
m·post лент R, переставленные случайно (одинаковое распределение весов). m = 1 и 3 заданы заранее.
"""
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "064_random_train"
N_ADD = 100_000

B = pl.DataFrame({"feed_id": np.load(ROOT / "data/cache/b1_full/train/feed.npy"), "h250": np.load(ROOT / "data/cache/b1_full/train/h250.npy")})
base = B.filter(pl.col("h250") % 5 == 0).select("feed_id", pl.lit(1.0).alias("w"))
s = pl.read_parquet(OUT / "select.parquet").join(B, on="feed_id", how="left")
e = s.filter((pl.col("n") >= 10) & (pl.col("npos") >= 1) & (pl.col("npos") < pl.col("n")) & pl.col("post_A_nolab").is_not_null()
             & (pl.col("h250") % 5 != 0) & (pl.col("h250") != 1))
O = e.sample(N_ADD, seed=1)
print("база", base.height, "кандидатов в добавку", e.height)
for h in "AB":
    R = e.sort(f"post_{h}_nolab", descending=True).head(N_ADD)
    post = R[f"post_{h}_nolab"].to_numpy()
    perm = np.random.default_rng(2).permutation(post)
    print(f"[{h}] R: апостериорная средняя {post.mean():.3f}, мин {post.min():.3f}; пересечение с O {R.join(O, on='feed_id').height}")
    for m in (1, 3):
        for name, add in (("R", R.select("feed_id", pl.Series("w", m * post))), ("O", O.select("feed_id", pl.Series("w", m * perm)))):
            lst = pl.concat([base, add])
            assert lst["feed_id"].is_unique().all()
            lst.write_parquet(OUT / f"step3_{h}_{name}{m}.parquet")
pl.concat([pl.read_parquet(OUT / f"step3_{h}_{n}1.parquet") for h in "AB" for n in "RO"]).select("feed_id").unique().write_parquet(OUT / "step3_all.parquet")
