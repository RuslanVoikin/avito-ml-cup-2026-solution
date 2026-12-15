"""How close two test submissions are: max |score difference|, within-feed z correlation, share of feeds with the same top candidate,
share of feeds with the identical order, mean Spearman correlation inside the feed.

    python compare_submissions.py A.parquet B.parquet
"""
import sys

import polars as pl

a, b = (pl.read_parquet(p).select("feed_id", "item_id", pl.col("score").cast(pl.Float64)) for p in sys.argv[1:3])
f = a.join(b, on=["feed_id", "item_id"], suffix="_b")
assert f.height == a.height == b.height, "the files have different rows"
f = f.with_columns(((pl.col(c) - pl.col(c).mean().over("feed_id")) / (pl.col(c).std().over("feed_id") + 1e-6)).alias(f"z{c[5:]}") for c in ("score", "score_b"))
f = f.with_columns(pl.col("score").rank("ordinal", descending=True).over("feed_id").alias("r1"), pl.col("score_b").rank("ordinal", descending=True).over("feed_id").alias("r2"))
per = f.group_by("feed_id").agg((pl.col("r1") == pl.col("r2")).all().alias("same"), pl.corr("r1", "r2").alias("spearman"),
                                pl.col("r2").filter(pl.col("r1") == 1).first().alias("top"))
print(f"rows {f.height}, feeds {per.height}")
print(f"max |diff| {(f['score'] - f['score_b']).abs().max():.4g}; z corr {f.select(pl.corr('z', 'z_b')).item():.6f}")
print(f"same top candidate {(per['top'] == 1).mean():.4f}; identical order {per['same'].mean():.4f}; mean Spearman in feed {per['spearman'].mean():.6f}")
