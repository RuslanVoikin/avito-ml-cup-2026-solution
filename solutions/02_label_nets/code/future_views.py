"""FV2 (2.12): the number of LATER feeds of other users whose history holds a view (type 1) of the candidate item, within the next 24 hours and
3 days after the feed (the "future popularity" idea). Label-free.

    python future_views.py --target val --target test --target train:L

For a candidate (item, feed time t, user u): the number of DISTINCT feeds with time in (t, t + W] (strict lower, inclusive upper bound), W = 24 h and 3 d,
whose history has a type-1 event of the item, counted once per (feed, item); a history event is dated by the timestamp of the feed that holds it;
feeds of the SAME USER are never counted (a later feed of the same person would carry the click of this one; the scored feeds are the user's last
ones, so this costs nothing at test time and keeps train, val and test alike).
  val   pool = val and test feeds                (the window to the end of the split is not used: the same two windows everywhere)
  test  pool = test feeds
  train pool = a 2% sample of train feeds by user bucket (as item_stats.py): ~5 thousand feeds a day, the density of val and test; users of the
          first sample read the second one and everybody else the first, so a feed never reads its own user's feeds.

Output `fviews.npy`, float16 [candidates, 2] = log1p(count 24 h), log1p(count 3 d), in the candidate order of the nn cache folder.
Read as `--extra-columns fviews` (train_nn.py).
"""
import time
from pathlib import Path

import click
import numpy as np
import polars as pl

import features
import repro
import train_nn

SAMPLE = 2  # percent of train feeds per sample (as item_stats.py)
WINDOWS = (86400, 3 * 86400)
T0 = time.time()


def log(message):
    print(f"[{time.time() - T0:6.0f} s] {message}", flush=True)


def bucket() -> pl.Expr:
    return (pl.when(pl.col("user_id") != 0).then(pl.col("user_id")).otherwise(pl.col("feed_id")).hash(seed=1) % 100).cast(pl.Int8)


def view_pairs(files, keep=None) -> pl.DataFrame:
    """Distinct (feed, item) with a view event: columns user, item, time."""
    out = []
    for start in range(0, len(files), 16):
        d = pl.concat([pl.read_parquet(p, columns=["feed_id", "user_id", "timestamp", "history__item_id", "history__event_type"]) for p in files[start:start + 16]])
        if keep is not None:
            d = d.filter(keep(d))
        d = d.explode(["history__item_id", "history__event_type"]).filter(pl.col("history__event_type") == 1)
        out.append(d.select("feed_id", pl.col("user_id").cast(pl.Int64).alias("user"), pl.col("timestamp").cast(pl.Int64).alias("time"), pl.col("history__item_id").cast(pl.Int64).alias("item")).drop_nulls().unique(["feed_id", "item"]).drop("feed_id"))
    return pl.concat(out)


def counts(pool: pl.DataFrame, item: np.ndarray, time_: np.ndarray, user: np.ndarray, same_user: bool) -> np.ndarray:
    """[rows, 2] counts in (t, t + W] of pool pairs of the row's item, minus (if same_user) those of the row's own user."""
    keys = np.sort((pool["item"].to_numpy() << 33) | pool["time"].to_numpy())
    row = (item << 33) | time_
    first = np.searchsorted(keys, row, side="right")
    result = np.stack([(np.searchsorted(keys, row + w, side="right") - first) for w in WINDOWS], axis=1).astype(np.float32)
    if same_user:
        pair = np.sort((pool["item"].to_numpy() << 24) | pool["user"].to_numpy())  # a user id fits in 24 bits (checked below)
        assert pool["user"].max() < (1 << 24)
        ident, inverse = np.unique(pair, return_inverse=True)
        pool_id = np.searchsorted(ident, (pool["item"].to_numpy() << 24) | pool["user"].to_numpy())
        keys_u = np.sort((pool_id << 33) | pool["time"].to_numpy())
        row_pair = (item << 24) | user
        place = np.clip(np.searchsorted(ident, row_pair), 0, len(ident) - 1)
        known = ident[place] == row_pair
        row_u = (place.astype(np.int64) << 33) | time_
        first_u = np.searchsorted(keys_u, row_u, side="right")
        for column, w in enumerate(WINDOWS):
            own = np.searchsorted(keys_u, row_u + w, side="right") - first_u
            result[:, column] -= np.where(known, own, 0)
    return np.maximum(result, 0)


def build(split: str, part: str | None) -> None:
    folder = train_nn.cache_folder(split, part)
    sizes = np.diff(np.load(folder / "offsets.npy"))
    users = pl.concat([pl.read_parquet(p, columns=["feed_id", "user_id"]) for p in features.parts(split, part)])
    feed_time = np.load(folder / "timestamp.npy").astype(np.int64)
    item = np.load(folder / "item_id.npy").astype(np.int64)
    time_ = np.repeat(feed_time, sizes)
    user = np.repeat(users["user_id"].to_numpy().astype(np.int64), sizes)
    if split == "train":
        first = view_pairs(features.parts("train", part), lambda d: d.with_columns(bucket().alias("b")).get_column("b") < SAMPLE)
        second = view_pairs(features.parts("train", part), lambda d: (lambda b: (b >= SAMPLE) & (b < 2 * SAMPLE))(d.with_columns(bucket().alias("b")).get_column("b")))
        log(f"train pools: {len(first)} and {len(second)} (feed, item) pairs")
        reads_second = (users.select(bucket())["user_id"].to_numpy() < SAMPLE)  # users of the first sample read the second pool
        rows_second = np.repeat(reads_second, sizes)
        result = np.zeros((len(item), 2), dtype=np.float32)
        for pool, rows in ((second, rows_second), (first, ~rows_second)):
            result[rows] = counts(pool, item[rows], time_[rows], user[rows], same_user=False)
    else:
        files = features.parts("val") + features.parts("test") if split == "val" else features.parts("test")
        pool = view_pairs(files)
        log(f"{split} pool: {len(pool)} (feed, item) pairs")
        result = counts(pool, item, time_, user, same_user=True)
    out = np.log1p(result).astype(np.float16)
    np.save(folder / "fviews.npy", out)
    log(f"{split}: {len(out)} rows, share > 0: 24 h {float((result[:, 0] > 0).mean()):.4f}, 3 d {float((result[:, 1] > 0).mean()):.4f}, mean log1p {out.astype(np.float32).mean(0)}")


@click.command()
@click.option("--target", multiple=True, default=["val", "test", "train:L"])
def main(target):
    captured = repro.capture(inputs=[])
    for t in target:
        split, _, part = t.partition(":")
        build(split, part or None)
    from repro import write
    write(Path("runs/future-views-build"), captured, targets=list(target))


if __name__ == "__main__":
    main()
