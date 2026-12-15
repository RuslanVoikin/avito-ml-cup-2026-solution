"""Item popularity for the network: how often an item occurs in user histories and among feed candidates.

    python item_stats.py --size M

For a feed of day d the counts cover train feeds of days d-9 .. d-3 (a 7-day window with a 3-day lag).
The lag keeps the feed's own outcome and anything later out of the count, and matches val, which starts
3 days after the end of train; test is 7-10 days after it and gets the last available window.
Fresh counts (columns 2-3) come from the feeds around the feed's own day, d-2 .. d+2 (label-free).
For val and test the source is every val and test feed. For train it is a 2% sample of train feeds, so the
density matches val and test (5-7 thousand feeds a day); users of that sample get their counts from a second,
disjoint sample, so a feed never counts its own user's later history.

Output in every nn cache folder: stats.npy, float16 [candidates, 7] = log1p of
  0 history events, lagged 7 days   1 shows, lagged 7 days
  2 history events, fresh           3 shows, fresh
  4 strong history events (type != 1), lagged 7 days   5 history events, all days so far   6 shows, all days so far
stats-stale.npy for val: the same with the lagged counts cut at 14.09, for the `stale` check.
"""

import click
import numpy as np
import polars as pl

import features
import train_nn

ORIGIN = 1788642000 // 86400  # day of 2026-09-06 MSK when counted from timestamp + 3 h
DAYS, LAG, WINDOW = 15, int(__import__("os").environ.get("ITEM_STATS_LAG", 3)), 7
SUFFIX = __import__("os").environ.get("ITEM_STATS_SUFFIX", "")
# SF1 (review 28.11): the lagged window of val 24.09 and of test ended on column DAYS - 1 = 20.09, a day without train data (train ends 19.09),
# so their 7-day counts held 6 days. ITEM_STATS_LAST=13 ITEM_STATS_TEST_SUFFIX=-fix writes val / test stats<suffix>.npy ending on 19.09 (train untouched).
LAST = int(__import__("os").environ.get("ITEM_STATS_LAST", DAYS - 1))
TEST_SUFFIX = __import__("os").environ.get("ITEM_STATS_TEST_SUFFIX", "")  # AU11 (22.11): ITEM_STATS_LAG=7 ITEM_STATS_SUFFIX=-lag7 writes stats-lag7.npy for train only


def day_of(timestamp: np.ndarray) -> np.ndarray:
    return (timestamp.astype(np.int64) + 3 * 3600) // 86400


def daily_counts(column: str, items: int, origin: int, strong: bool = False) -> np.ndarray:
    """[items, DAYS] occurrences of every item per train day, from all train parts; strong = only events of type != 1."""
    counts = np.zeros((items, DAYS), dtype=np.int32)
    files = features.parts("train", "L")
    columns = ["timestamp", column] + (["history__event_type"] if strong else [])
    for start in range(0, len(files), 16):
        feeds = pl.concat([pl.read_parquet(part, columns=columns) for part in files[start : start + 16]])
        day = np.repeat(day_of(feeds["timestamp"].to_numpy()) - origin, feeds[column].list.len().to_numpy())
        item = feeds[column].explode().drop_nulls().to_numpy().astype(np.int64)
        keep = (day >= 0) & (day < DAYS)
        if strong:
            keep &= feeds["history__event_type"].explode().drop_nulls().to_numpy() != 1
        keys, number = np.unique(item[keep] * DAYS + day[keep], return_counts=True)
        counts.reshape(-1)[keys] += number.astype(np.int32)
    return counts


def windowed(counts: np.ndarray, window: int | None = WINDOW) -> np.ndarray:
    """table[item, k] = occurrences in days k-window+1 .. k (all days up to k without a window), as float16 log1p; column DAYS is zeros (nothing known)."""
    total = np.cumsum(counts, axis=1, dtype=np.int32)
    if window is not None:
        total[:, window:] -= total[:, :-window].copy()
    return np.concatenate([np.log1p(total).astype(np.float16), np.zeros((len(total), 1), dtype=np.float16)], axis=1)


SAMPLE, AROUND = 2, 2  # percent of train feeds per sample; days on each side of the feed's day


def bucket() -> pl.Expr:
    """0..99 by user; unknown users (user_id 0) are told apart by feed."""
    return (pl.when(pl.col("user_id") != 0).then(pl.col("user_id")).otherwise(pl.col("feed_id")).hash(seed=1) % 100).cast(pl.Int8)


def occurrences(feeds: pl.DataFrame, origin: int) -> pl.DataFrame:
    """One row per (item, day, sample) with the number of history events and of shows in these feeds."""
    feeds = feeds.with_columns(((pl.col("timestamp").cast(pl.Int64) + 3 * 3600) // 86400 - origin).cast(pl.Int16).alias("day"))
    keys = ["item_id", "day", "sample"]
    events = feeds.select(pl.col("history__item_id").alias("item_id"), "day", "sample").explode("item_id").drop_nulls().group_by(keys).agg(pl.len().alias("events"))
    shows = feeds.select("item_id", "day", "sample").explode("item_id").group_by(keys).agg(pl.len().alias("shows"))
    return events.join(shows, on=keys, how="full", coalesce=True).fill_null(0)


def around(table: pl.DataFrame, feeds: pl.DataFrame) -> pl.DataFrame:
    """For every (item, d, sample): occurrences in days d-AROUND .. d+AROUND per 10 thousand feeds of that window.

    The number of feeds around a day differs a lot between days of val and test, so raw counts are not comparable.
    """
    spread = lambda frame: pl.concat([frame.with_columns((pl.col("day") + shift).cast(pl.Int16)) for shift in range(-AROUND, AROUND + 1)])
    counts = spread(table).group_by("item_id", "day", "sample").agg(pl.col("events").sum(), pl.col("shows").sum())
    window = spread(feeds).group_by("day", "sample").agg(pl.col("feeds").sum())
    scale = 10_000 / pl.col("feeds")
    return counts.join(window, on=["day", "sample"]).with_columns((pl.col("events") * scale).cast(pl.Float32), (pl.col("shows") * scale).cast(pl.Float32), (scale).cast(pl.Float32).alias("one"))


def feeds_per_day(feeds: pl.DataFrame, origin: int) -> pl.DataFrame:
    day = ((pl.col("timestamp").cast(pl.Int64) + 3 * 3600) // 86400 - origin).cast(pl.Int16).alias("day")
    return feeds.select(day, "sample").group_by("day", "sample").agg(pl.len().alias("feeds"))


def fresh_tables(origin: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    columns = ["feed_id", "user_id", "timestamp", "item_id", "history__item_id"]
    parts, numbers = [], []
    files = features.parts("train", "L")
    for start in range(0, len(files), 16):
        feeds = pl.concat([pl.read_parquet(part, columns=columns) for part in files[start : start + 16]]).with_columns(bucket().alias("bucket"))
        feeds = feeds.filter(pl.col("bucket") < 2 * SAMPLE).with_columns((pl.col("bucket") >= SAMPLE).cast(pl.Int8).alias("sample"))
        parts.append(occurrences(feeds, origin))
        numbers.append(feeds_per_day(feeds, origin))
    numbers = pl.concat(numbers).group_by("day", "sample").agg(pl.col("feeds").sum())
    train = around(pl.concat(parts).group_by("item_id", "day", "sample").agg(pl.col("events").sum(), pl.col("shows").sum()), numbers)
    split = pl.concat([pl.read_parquet(part, columns=columns) for name in ("val", "test") for part in features.parts(name)]).with_columns(pl.lit(0, dtype=pl.Int8).alias("sample"))
    return train, around(occurrences(split, origin), feeds_per_day(split, origin))


def fresh(split: str, part: str | None, tables: tuple[pl.DataFrame, pl.DataFrame], origin: int) -> np.ndarray:
    """[candidates, 2] log1p of fresh history events and shows per 10 thousand feeds, in the candidate order of the nn cache."""
    folder = train_nn.cache_folder(split, part)
    sizes = np.diff(np.load(folder / "offsets.npy"))
    feeds = pl.concat([pl.read_parquet(file, columns=["feed_id", "user_id"]) for file in features.parts(split, part)])
    day = (day_of(np.load(folder / "timestamp.npy")) - origin).astype(np.int16)
    if split == "train":
        # A user of the first sample reads the second one and everybody else the first: never their own feeds.
        sample = (feeds.select(bucket())["user_id"].to_numpy() < SAMPLE).astype(np.int8)
        table = tables[0]
    else:
        sample, table = np.zeros(len(feeds), dtype=np.int8), tables[1]
    result = np.zeros((int(sizes.sum()), 2), dtype=np.float16)
    item, starts = np.load(folder / "item_id.npy"), np.concatenate([[0], np.cumsum(sizes)])
    step = 400_000  # feeds per chunk
    for first in range(0, len(sizes), step):
        last = min(first + step, len(sizes))
        rows = slice(starts[first], starts[last])
        frame = pl.DataFrame({"item_id": item[rows], "day": np.repeat(day[first:last], sizes[first:last]), "sample": np.repeat(sample[first:last], sizes[first:last])})
        joined = frame.with_row_index("row").join(table, on=["item_id", "day", "sample"], how="left").sort("row").fill_null(0)
        counts = joined.select("events", "shows").to_numpy().astype(np.float32)
        if split != "train":
            # The feed itself is among the val and test feeds; a train feed is never in the sample it reads.
            counts[:, 1] = np.maximum(counts[:, 1] - joined["one"].to_numpy(), 0)
        result[rows] = np.log1p(counts).astype(np.float16)
    return result


@click.command()
@click.option("--size", multiple=True, default=["M"], help="Train sizes whose nn cache gets stats.npy; val and test always do.")
def main(size):
    probe = np.load(train_nn.cache_folder("train", "M") / "timestamp.npy")
    origin = int(day_of(probe).min())
    items = 111_400_000
    events, shows = daily_counts("history__item_id", items, origin), daily_counts("item_id", items, origin)
    tables = [windowed(events), windowed(shows), windowed(daily_counts("history__item_id", items, origin, strong=True)), windowed(events, None), windowed(shows, None)]
    del events, shows
    recent = fresh_tables(origin)
    stale_day = 8  # 14.09, the last day of the `stale` train
    targets = [("val", None, DAYS - 1, "stats"), ("val", None, stale_day, "stats-stale"), ("test", None, DAYS - 1, "stats"), *[("train", one, DAYS - 1, "stats") for one in size]]
    if TEST_SUFFIX:  # SF1: val and test only, lagged window ending on LAST
        targets = [("val", None, LAST, f"stats{TEST_SUFFIX}"), ("test", None, LAST, f"stats{TEST_SUFFIX}")]
    if SUFFIX:  # AU11: another lag for the train feeds only
        targets = [("train", one, DAYS - 1, f"stats{SUFFIX}") for one in size]
    for split, part, last, name in targets:
        folder = train_nn.cache_folder(split, part)
        offsets, item = np.load(folder / "offsets.npy"), np.load(folder / "item_id.npy").astype(np.int64)
        day = np.repeat(day_of(np.load(folder / "timestamp.npy")) - origin, np.diff(offsets))
        column = np.clip(day - LAG, -1, last)
        column[column < 0] = DAYS  # nothing known yet
        inside = item < items
        stats = np.zeros((len(item), len(tables) + 2), dtype=np.float16)
        for index, table in zip((0, 1, 4, 5, 6), tables):
            stats[inside, index] = table[item[inside], column[inside]]
        stats[:, 2:4] = fresh(split, part, recent, origin)
        temporary = folder / f"{name}.partial"  # written aside and renamed, so a starting run never reads half a file
        with open(temporary, "wb") as file:
            np.save(file, stats)
        temporary.replace(folder / f"{name}.npy")
        click.echo(f"{name}: ", nl=False)
        click.echo(f"{split} {part or ''}: {len(item)} candidates, with history events {np.mean(stats[:, 0] > 0):.1%}, with shows {np.mean(stats[:, 1] > 0):.1%}, fresh events {np.mean(stats[:, 2] > 0):.1%}, fresh shows {np.mean(stats[:, 3] > 0):.1%}")


if __name__ == "__main__":
    main()
