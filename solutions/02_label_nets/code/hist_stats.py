"""AR8: popularity of the item of every history event, for the event token (item_stats.py counts, per event).

    python hist_stats.py --size M

hstats.npy, float16 [feeds, HISTORY, 4], cache order, events newest first as history_item (padding: 0):
    0 history events of the item, train days d-9 .. d-3   1 shows of the item, same window
    2 history events, all train days up to d-3             3 shows, all days up to d-3
(log1p, d = the feed's day; item_stats.py tables). Val also gets hstats-stale.npy (cut at 14.09).
"""

import click
import numpy as np
import polars as pl

import features
import item_stats
import train_nn


def history_ids(split: str, size: str | None, folder) -> np.ndarray:
    """[feeds, HISTORY] raw history item ids in cache order, -1 = padding."""
    frame = pl.concat([pl.read_parquet(part, columns=["feed_id", "history__item_id"]) for part in features.parts(split, size)])
    frame = pl.DataFrame({"feed_id": np.load(folder / "feed_id.npy")}).with_row_index("row").join(frame, on="feed_id", how="left").sort("row")
    lengths = np.minimum(frame["history__item_id"].list.len().fill_null(0).to_numpy(), train_nn.HISTORY)
    flat = frame.select(pl.col("history__item_id").list.head(train_nn.HISTORY)).explode("history__item_id")["history__item_id"].drop_nulls().to_numpy().astype(np.int64)
    out = np.full((frame.height, train_nn.HISTORY), -1, dtype=np.int64)
    out[np.arange(train_nn.HISTORY)[None, :] < lengths[:, None]] = flat
    return out


@click.command()
@click.option("--size", multiple=True, default=["M"])
def main(size):
    origin = int(item_stats.day_of(np.load(train_nn.cache_folder("train", "M") / "timestamp.npy")).min())
    items = 111_400_000
    events = item_stats.daily_counts("history__item_id", items, origin)
    shows = item_stats.daily_counts("item_id", items, origin)
    tables = [item_stats.windowed(events), item_stats.windowed(shows), item_stats.windowed(events, None), item_stats.windowed(shows, None)]
    del events, shows
    targets = [("val", None, item_stats.DAYS - 1, "hstats"), ("val", None, 8, "hstats-stale"), ("test", None, item_stats.DAYS - 1, "hstats")] + [("train", one, item_stats.DAYS - 1, "hstats") for one in size]
    cached = {}
    for split, part, last, name in targets:
        folder = train_nn.cache_folder(split, part)
        if (split, part) not in cached:
            cached = {(split, part): history_ids(split, part, folder)}
        ids = cached[(split, part)]
        day = item_stats.day_of(np.load(folder / "timestamp.npy")) - origin
        column = np.clip(day - item_stats.LAG, -1, last)
        column[column < 0] = item_stats.DAYS
        column = np.broadcast_to(column[:, None], ids.shape)
        inside = (ids >= 0) & (ids < items)
        out = np.zeros(ids.shape + (4,), dtype=np.float16)
        for index, table in enumerate(tables):
            out[..., index][inside] = table[ids[inside], column[inside]]
        np.save(folder / f"{name}.npy", out)
        click.echo(f"{name} {split} {part or ''}: {ids.shape[0]} feeds, events with history counts {np.mean(out[..., 0][inside] > 0):.1%}, with shows {np.mean(out[..., 1][inside] > 0):.1%}", nl=True)


if __name__ == "__main__":
    main()
