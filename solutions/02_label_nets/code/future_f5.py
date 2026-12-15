"""Plan line F (FF4): where the production counter f5 of an item went after the feed.

    python future_f5.py

f5 is an item counter of production that moves within hours (eda/17_floats.py). The same item is shown in other feeds of
the split, earlier and later; its f5 there tells what happened to the item around this feed. No labels are used.

Reference shows: for val and test every feed of val + test; for train a random SHARE of the train feeds, so that the
density of reference feeds per day is that of val + test. Shows to the same user are skipped.

Output `future.npy`, float16 [candidates, 8], in the nn cache folder of train M, val and test:
  0 has a later show   1 f5 there minus f5 here (x10)   2 log1p(days to it)
  3 has an earlier show  4 f5 here minus f5 there (x10)   5 log1p(days from it)
  6 max f5 among the other users' shows minus f5 here (x10, 0 if none)   7 log1p(number of other shows)
"""

import click
import numpy as np
import polars as pl

import features
import train_nn

SHARE = 0.07  # train: 100 thousand feeds a day in size M against 7 thousand in val and test
STEPS = 4  # how many neighbouring shows to walk over while they belong to the same user


def load(split: str, size: str | None):
    folder = train_nn.cache_folder(split, size)
    offsets = np.load(folder / "offsets.npy")
    lengths = np.diff(offsets)
    feed_id = np.load(folder / "feed_id.npy")
    users = pl.concat([pl.read_parquet(part, columns=["feed_id", "user_id"]) for part in features.parts(split, size)]).unique("feed_id")
    user = pl.DataFrame({"feed_id": feed_id}).join(users, on="feed_id", how="left")["user_id"].to_numpy()
    assert not np.isnan(user.astype(np.float64)).any()
    return dict(folder=folder, item=np.load(folder / "item_id.npy").astype(np.int64), f5=np.load(folder / "floats.npy", mmap_mode="r")[:, 4].astype(np.float32),
                time=np.repeat(np.load(folder / "timestamp.npy").astype(np.int64), lengths), user=np.repeat(user.astype(np.int64), lengths),
                feed=np.repeat(np.arange(len(lengths)), lengths), feeds=len(lengths), feed_id=feed_id)


def compute(query: dict, reference: dict) -> np.ndarray:
    """reference: item, time, user, f5 of the reference shows (any order)."""
    order = np.lexsort((reference["time"], reference["item"]))
    item, time, user, value = (reference[name][order] for name in ("item", "time", "user", "f5"))
    key = item * (1 << 32) + time
    own = query["item"] * (1 << 32) + query["time"]
    count = len(key)
    out = np.zeros((len(own), 8), dtype=np.float32)
    # Later shows: the first reference show of the item after this moment that belongs to another user.
    for column, side, direction in ((0, "right", 1), (3, "left", -1)):
        place = np.searchsorted(key, own, side=side) - (1 if direction < 0 else 0)
        found = np.zeros(len(own), dtype=bool)
        for _ in range(STEPS):
            inside = (place >= 0) & (place < count) & ~found
            safe = np.clip(place, 0, count - 1)
            same_item = inside & (item[safe] == query["item"])
            good = same_item & (user[safe] != query["user"])
            out[good, column] = 1
            out[good, column + 1] = direction * (value[safe[good]] - query["f5"][good]) * 10
            out[good, column + 2] = np.log1p(np.abs(time[safe[good]] - query["time"][good]) / 86400)
            found |= good
            place = np.where(same_item & ~good, place + direction, place)
            if not (same_item & ~good).any():
                break
    # Max f5 and the number of shows among other users: the top two users of every item cover the exclusion of the own user.
    frame = pl.DataFrame({"item": item, "user": user, "value": value}).group_by("item", "user").agg(pl.col("value").max(), pl.len().alias("n"))
    per_item = frame.sort("item", "value", descending=[False, True]).group_by("item", maintain_order=True).agg(
        pl.col("user").first().alias("top_user"), pl.col("value").first().alias("top"), pl.col("value").slice(1, 1).first().alias("second"), pl.col("n").sum().alias("shows"))
    mine = pl.DataFrame({"item": query["item"], "user": query["user"]}).join(per_item, on="item", how="left").join(frame.select("item", "user", pl.col("n").alias("own")), on=["item", "user"], how="left")
    best = mine.select(pl.when(pl.col("top_user") == pl.col("user")).then(pl.col("second")).otherwise(pl.col("top")).cast(pl.Float64).alias("best"))["best"].to_numpy()
    others = (mine["shows"].fill_null(0) - mine["own"].fill_null(0)).to_numpy()
    out[:, 6] = np.where(np.isnan(best), 0, (best - query["f5"]) * 10)
    out[:, 7] = np.log1p(np.maximum(others, 0))
    return out


HOUR = 3600


def compute_extra(query: dict, reference: dict) -> np.ndarray:
    """FF5, 16 columns: the trajectory of the item around the feed, from the reference shows (shows at the very same second excluded).
    0-5   log1p(number of shows) in (t, t+1h], (t, t+6h], (t, t+24h], [t-1h, t), [t-6h, t), [t-24h, t)
    6-13  flag and f5 change (x10) to the first show at least 6h later, 24h later, the last show at least 6h earlier, 24h earlier
    14-15 f5 change (x10) to the last show of the item in the reference and log1p(days to it), 0 if it is not later
    """
    order = np.lexsort((reference["time"], reference["item"]))
    item, time, value = (reference[name][order] for name in ("item", "time", "f5"))
    key = item * (1 << 32) + time
    own = query["item"] * (1 << 32) + query["time"]
    count = len(key)
    out = np.zeros((len(own), 16), dtype=np.float32)
    after, before = np.searchsorted(key, own, side="right"), np.searchsorted(key, own, side="left")
    for column, window in enumerate((HOUR, 6 * HOUR, 24 * HOUR)):
        out[:, column] = np.log1p(np.searchsorted(key, own + window, side="right") - after)
        out[:, column + 3] = np.log1p(before - np.searchsorted(key, own - window, side="left"))
    for column, shift in ((6, 6 * HOUR), (8, 24 * HOUR), (10, -6 * HOUR), (12, -24 * HOUR)):
        place = np.searchsorted(key, own + shift, side="left") if shift > 0 else np.searchsorted(key, own + shift, side="right") - 1
        safe = np.clip(place, 0, count - 1)
        good = (place >= 0) & (place < count) & (item[safe] == query["item"])
        out[good, column] = 1
        out[good, column + 1] = np.sign(shift) * (value[safe[good]] - query["f5"][good]) * 10
    last = np.searchsorted(item, query["item"], side="right") - 1  # the last reference show of the item
    safe = np.clip(last, 0, count - 1)
    good = (last >= 0) & (item[safe] == query["item"]) & (time[safe] > query["time"])
    out[good, 14] = (value[safe[good]] - query["f5"][good]) * 10
    out[good, 15] = np.log1p((time[safe[good]] - query["time"][good]) / 86400)
    return out


def neighbour_times(query: dict, reference: dict, item, time, user) -> tuple[np.ndarray, np.ndarray]:
    """Times of the next and the previous reference show of the item to another user (-1 if none), as in compute()."""
    key = item * (1 << 32) + time
    own = query["item"] * (1 << 32) + query["time"]
    count = len(key)
    result = []
    for side, direction in (("right", 1), ("left", -1)):
        place = np.searchsorted(key, own, side=side) - (1 if direction < 0 else 0)
        found = np.full(len(own), -1, dtype=np.int64)
        for _ in range(STEPS):
            inside = (place >= 0) & (place < count) & (found < 0)
            safe = np.clip(place, 0, count - 1)
            same_item = inside & (item[safe] == query["item"])
            good = same_item & (user[safe] != query["user"])
            found[good] = time[safe[good]]
            place = np.where(same_item & ~good, place + direction, place)
            if not (same_item & ~good).any():
                break
        result.append(found)
    return result[0], result[1]


def compute_gaps(query: dict, reference: dict) -> np.ndarray:
    """FT1/FT2, 8 columns: time between shows measured in reference feeds (night has few feeds) and the activity around the feed.
    0 log1p(reference feeds between this feed and the next show of the item to another user), 0 if none
    1 log1p(reference feeds between the previous such show and this feed), 0 if none
    2 log1p(expected gap of the item: reference feeds between its first and last show / (shows - 1)), 0 if fewer than 2 shows
    3 log1p(gap to the next show, or to the end of the reference if none) minus column 2 (0 if column 2 is 0): an absence
      much longer than usual for the item means production stopped showing it
    4 log1p(reference feeds after this feed until the end of the reference): how much room a later show had
    5 log1p(reference feeds within +-1 hour of the feed): activity at that moment
    6, 7 sin and cos of the Moscow hour of the feed
    reference["feed_times"]: sorted timestamps of the reference feeds (one per feed)."""
    order = np.lexsort((reference["time"], reference["item"]))
    item, time, user = (reference[name][order] for name in ("item", "time", "user"))
    feeds = reference["feed_times"]
    rank = lambda t: np.searchsorted(feeds, t, side="left")
    later, earlier = neighbour_times(query, reference, item, time, user)
    here = rank(query["time"])
    here_after = np.searchsorted(feeds, query["time"], side="right")
    out = np.zeros((len(here), 8), dtype=np.float32)
    has_later, has_earlier = later >= 0, earlier >= 0
    out[has_later, 0] = np.log1p(rank(later[has_later]) - here_after[has_later])
    out[has_earlier, 1] = np.log1p(here[has_earlier] - np.searchsorted(feeds, earlier[has_earlier], side="right"))
    # expected gap per item from all its reference shows
    starts = np.r_[0, np.flatnonzero(item[1:] != item[:-1]) + 1]
    ends = np.r_[starts[1:], len(item)] - 1
    span = rank(time[ends]) - rank(time[starts])
    shows = ends - starts + 1
    expected = np.where(shows > 1, span / np.maximum(shows - 1, 1), 0.0)
    where = np.searchsorted(item[starts], query["item"])
    safe = np.clip(where, 0, len(starts) - 1)
    known = item[starts][safe] == query["item"]
    exp_q = np.where(known, expected[safe], 0.0)
    out[:, 2] = np.log1p(exp_q)
    remaining = len(feeds) - here_after
    gap = np.where(has_later, out[:, 0], np.log1p(remaining))
    out[:, 3] = np.where(exp_q > 0, gap - out[:, 2], 0)
    out[:, 4] = np.log1p(remaining)
    out[:, 5] = np.log1p(np.searchsorted(feeds, query["time"] + HOUR, side="right") - np.searchsorted(feeds, query["time"] - HOUR, side="left"))
    angle = ((query["time"] + 3 * HOUR) % 86400) / 86400 * 2 * np.pi
    out[:, 6], out[:, 7] = np.sin(angle), np.cos(angle)
    return out


def chunked(query: dict, reference: dict, size: int = 20_000_000, function=None) -> np.ndarray:
    """compute() over pieces of the query rows: the joins of all 247M rows of train L do not fit in memory."""
    function = function or compute
    return np.concatenate([function({name: query[name][start : start + size] for name in ("item", "time", "user", "f5")}, reference) for start in range(0, len(query["item"]), size)])


@click.command()
@click.option("--size", default="M", help="Train size; the share of reference feeds keeps about 7 thousand feeds a day.")
@click.option("--splits/--no-splits", default=True, help="Also (re)build val and test.")
@click.option("--extra", is_flag=True, help="FF5: write future2.npy (compute_extra) instead of future.npy.")
@click.option("--seed", default=0, help="FR1: another draw of the train reference feeds, written as future-r<seed>.npy (train only).")
@click.option("--gaps", is_flag=True, help="FT1/FT2: write ftgap.npy (compute_gaps), read with --extra-columns ftgap.")
def main(size, splits, extra, seed, gaps):
    function, output = (compute_extra, "future2.npy") if extra else (compute, "future.npy" if seed == 0 else f"future-r{seed}.npy")
    if gaps:
        function, output = compute_gaps, "ftgap.npy"
    splits = splits and seed == 0
    val, test = load("val", None), load("test", None)
    reference = {name: np.concatenate([val[name], test[name]]) for name in ("item", "time", "user", "f5")}
    reference["feed_times"] = np.sort(np.concatenate([np.load(part["folder"] / "timestamp.npy").astype(np.int64) for part in (val, test)]))
    for part in ((val, test) if splits else ()):
        result = function(part, reference)
        np.save(part["folder"] / output, result.astype(np.float16))
        if extra or gaps:
            click.echo(f"{part['folder'].name}: mean columns {np.round(result.mean(0), 3).tolist()}")
            continue
        click.echo(f"{part['folder'].name}: later show {result[:, 0].mean():.1%}, earlier {result[:, 3].mean():.1%}, later delta mean {result[result[:, 0] > 0, 1].mean():+.3f}, other shows > 0: {np.mean(result[:, 7] > 0):.1%}")
    train = load("train", size)
    share = SHARE * 1_182_775 / train["feeds"]  # M has 1 182 775 feeds
    chosen = np.random.default_rng(seed).random(train["feeds"]) < share
    rows = chosen[train["feed"]]
    train_reference = {name: train[name][rows] for name in ("item", "time", "user", "f5")}
    train_reference["feed_times"] = np.sort(np.load(train["folder"] / "timestamp.npy").astype(np.int64)[chosen])
    result = chunked(train, train_reference, function=function)
    np.save(train["folder"] / output, result.astype(np.float16))
    if extra or gaps:
        click.echo(f"train: mean columns {np.round(result.mean(0), 3).tolist()}")
        return
    click.echo(f"train: reference feeds {chosen.sum()}, later show {result[:, 0].mean():.1%}, earlier {result[:, 3].mean():.1%}, later delta mean {result[result[:, 0] > 0, 1].mean():+.3f}, other shows > 0: {np.mean(result[:, 7] > 0):.1%}")
    day = train["time"] // 86400
    for value in np.unique(day)[-4:]:
        click.echo(f"  train day {value}: later show {result[day == value, 0].mean():.1%}, earlier {result[day == value, 3].mean():.1%}")


if __name__ == "__main__":
    main()
