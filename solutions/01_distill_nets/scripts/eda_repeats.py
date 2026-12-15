"""EDA: were val/test candidates already shown to the same user in train, and with what outcome?"""

from pathlib import Path

import numpy as np
import polars as pl

from avito.collab import candidates
from avito.io import Split

compact = Path("data/compact")
train = candidates([Split(d) for d in sorted(compact.glob("train_*_*"))]).filter(pl.col("user") != 0)
shown = train.group_by("user", "item").agg(
    pl.len().alias("times"), pl.col("y").max().alias("clicked"), pl.col("pos").min().alias("best_pos")
)
users = train.select("user").unique()
print(f"train (user,item) pairs: {shown.height:,}; repeated within train: {(shown['times'] > 1).mean():.4f}")
for name in ("val", "test"):
    split = Split(compact / name)
    cands = candidates([split]).filter(pl.col("user") != 0)
    seen_user = cands.join(users.with_columns(pl.lit(True).alias("user_in_train")), on="user", how="left")
    joined = seen_user.join(shown, on=["user", "item"], how="left")
    print(f"\n{name}: candidates of known users {joined.height:,}; user has train feeds: {joined['user_in_train'].fill_null(False).mean():.3f}; "
          f"candidate shown to same user in train: {joined['times'].is_not_null().mean():.4f}")
    if "y" in joined.columns:
        print(joined.group_by(
            pl.when(pl.col("times").is_null()).then(pl.lit("not shown"))
            .when(pl.col("clicked") == 1).then(pl.lit("shown, clicked"))
            .otherwise(pl.lit("shown, not clicked")).alias("group"),
            pl.col("user_in_train").fill_null(False).alias("user_in_train"),
        ).agg(pl.len(), pl.col("y").mean().round(4).alias("target_rate")).sort("group", "user_in_train").rows())
