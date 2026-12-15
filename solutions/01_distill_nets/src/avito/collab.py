"""Collaborative features that need many feeds at once (run on the full data).

Rows of every returned frame follow the candidate order of the converted split dirs,
so they can be concatenated horizontally with avito.features output.

A. item stats from train labels, strictly before the feed time for train rows and
   over the whole train for val/test rows: impressions, clicks, smoothed CTR,
   COEC (clicks over clicks expected at the shown positions), first/last seen age;
B. item popularity in histories of *other* users of the same split, per 10K feeds;
C. leak_later: the candidate shows up in the history of a later feed of the same
   user in the same split (toggle).
"""

from __future__ import annotations

import numpy as np
import polars as pl

from avito.io import Split

PRIOR_N = 20.0  # pseudo-impressions for the smoothed CTR
PRIOR_E = 2.0  # pseudo-expected-clicks for the smoothed COEC
COLLAB_VERSION = "c1"


def candidates(splits: list[Split]) -> pl.DataFrame:
    """Candidate rows of several converted chunks with chunk number and row order."""
    frames = []
    for number, split in enumerate(splits):
        sizes = np.diff(np.asarray(split.cand_off))
        frame = {
            "chunk": np.full(int(sizes.sum()), number, np.int16),
            "row": np.arange(int(sizes.sum()), dtype=np.int32),
            "item": np.asarray(split.cand_item),
            "user": np.repeat(np.asarray(split.user_id), sizes),
            "ts": np.repeat(np.asarray(split.timestamp), sizes),
        }
        if split.has("cand_pos"):
            frame["pos"] = np.asarray(split.cand_pos)
        if split.has("cand_target"):
            frame["y"] = np.asarray(split.cand_target)
        frames.append(pl.DataFrame(frame))
    return pl.concat(frames)


def history_events(splits: list[Split]) -> pl.DataFrame:
    """(user, item, feed timestamp) of every history event of the chunks."""
    frames = []
    for split in splits:
        sizes = np.diff(np.asarray(split.hist_off))
        frames.append(pl.DataFrame({
            "user": np.repeat(np.asarray(split.user_id), sizes),
            "item": np.asarray(split.hist_item),
            "ts": np.repeat(np.asarray(split.timestamp), sizes),
        }))
    return pl.concat(frames)


def position_ctr(train: pl.DataFrame) -> pl.DataFrame:
    return train.group_by("pos").agg(pl.col("y").mean().alias("pos_ctr"))


def item_stats_before(train: pl.DataFrame) -> pl.DataFrame:
    """Per train row: item stats over strictly earlier train feeds."""
    expected = train.join(position_ctr(train), on="pos", how="left")
    per_time = (
        expected.group_by("item", "ts")
        .agg(pl.len().alias("n"), pl.col("y").sum().cast(pl.Float64).alias("c"), pl.col("pos_ctr").sum().alias("e"))
        .sort("item", "ts")
        .with_columns(
            (pl.col(x).cum_sum().over("item") - pl.col(x)).alias(f"{x}_before") for x in ("n", "c", "e")
        )
        .with_columns(
            pl.col("ts").first().over("item").alias("first_ts"),
            pl.col("ts").shift(1).over("item").alias("last_ts"),
        )
        .select("item", "ts", "n_before", "c_before", "e_before", "first_ts", "last_ts")
    )
    out = train.select("chunk", "row", "item", "ts").join(per_time, on=["item", "ts"], how="left")
    seen = pl.col("n_before") > 0
    return out.with_columns(
        pl.when(seen).then(pl.col("first_ts")).otherwise(None).alias("first_ts"),
        pl.when(seen).then(pl.col("last_ts")).otherwise(None).alias("last_ts"),
    ).rename({"n_before": "n", "c_before": "c", "e_before": "e"})


def item_stats_total(train: pl.DataFrame) -> pl.DataFrame:
    """Per item: stats over the whole train (used for val / test rows)."""
    expected = train.join(position_ctr(train), on="pos", how="left")
    return expected.group_by("item").agg(
        pl.len().alias("n"),
        pl.col("y").sum().cast(pl.Float64).alias("c"),
        pl.col("pos_ctr").sum().alias("e"),
        pl.col("ts").min().alias("first_ts"),
        pl.col("ts").max().alias("last_ts"),
    )


def item_features(rows: pl.DataFrame, prior_ctr: float) -> pl.DataFrame:
    """rows: chunk, row, ts, n, c, e, first_ts, last_ts (nulls for unseen items)."""
    n = pl.col("n").fill_null(0).cast(pl.Float64)
    c = pl.col("c").fill_null(0.0)
    e = pl.col("e").fill_null(0.0)
    return rows.select(
        "chunk", "row",
        n.log1p().cast(pl.Float32).alias("it_log_n"),
        c.cast(pl.Float32).alias("it_clicks"),
        ((c + PRIOR_N * prior_ctr) / (n + PRIOR_N)).cast(pl.Float32).alias("it_ctr"),
        ((c + PRIOR_E) / (e + PRIOR_E)).cast(pl.Float32).alias("it_coec"),
        ((pl.col("ts") - pl.col("first_ts")) / 3600).cast(pl.Float32).alias("it_age_first_h"),
        ((pl.col("ts") - pl.col("last_ts")) / 3600).cast(pl.Float32).alias("it_age_last_h"),
    )


TS_BITS = 21  # seconds since the split start; 2**21 s ≈ 24 days
WINDOWS = {  # name: (start, end) in seconds relative to the feed time, both ends inclusive
    "w12": (-12 * 3600, 12 * 3600),
    "w48": (-48 * 3600, 48 * 3600),
    "past24": (-24 * 3600, -1),
    "next24": (1, 24 * 3600),
}


def _keys(item: np.ndarray, ts: np.ndarray, t0: int) -> np.ndarray:
    return (item.astype(np.int64) << TS_BITS) | (ts.astype(np.int64) - t0)


def _window_counts(sorted_keys, item, ts, t0, start, end) -> np.ndarray:
    """How many keys of each item fall into [ts + start, ts + end]."""
    base = item.astype(np.int64) << TS_BITS
    rel = ts.astype(np.int64) - t0
    lo = base | np.clip(rel + start, 0, 2**TS_BITS - 1)
    hi = base | np.clip(rel + end, 0, 2**TS_BITS - 1)
    return np.searchsorted(sorted_keys, hi, side="right") - np.searchsorted(sorted_keys, lo, side="left")


def window_features(cands: pl.DataFrame, events: pl.DataFrame, feed_ts: np.ndarray) -> pl.DataFrame:
    """Time-local popularity (history occurrences, own user excluded) and exposure (candidate
    occurrences in other feeds) of each candidate's item, per 1K feeds of the same window.
    Equal windows make train (14 days) and val/test (3-4 days) comparable."""
    t0 = int(min(feed_ts.min(), cands["ts"].min()))
    item, ts = cands["item"].to_numpy(), cands["ts"].to_numpy()
    hist_keys = np.sort(_keys(events["item"].to_numpy(), events["ts"].to_numpy(), t0))
    cand_keys = np.sort(_keys(item, ts, t0))
    feed_rel = np.sort(feed_ts.astype(np.int64) - t0)
    rel = ts.astype(np.int64) - t0

    # Own user's other feeds that hold the item in their history (excluded: that is the leak).
    # Only (user, item) pairs that are also candidates matter, so filter events down first.
    indexed = cands.select("user", "item", "ts").with_row_index("idx")
    pairs = indexed.filter(pl.col("user") != 0).select("user", "item").unique()
    own = (
        events.join(pairs, on=["user", "item"], how="semi")
        .join(indexed, on=["user", "item"], how="inner", suffix="_cand")
        .select("idx", (pl.col("ts") - pl.col("ts_cand")).alias("dt"))
    )
    out = {"chunk": cands["chunk"].to_numpy(), "row": cands["row"].to_numpy()}
    for name, (start, end) in WINDOWS.items():
        feeds = np.searchsorted(feed_rel, rel + end, side="right") - np.searchsorted(feed_rel, rel + start, side="left")
        # Windows cut by the split edges hold few feeds: floor the denominator to avoid inflated rates.
        scale = 1e3 / np.maximum(feeds, 0.5 * np.median(feeds))
        inside = own.filter(pl.col("dt").is_between(start, end))["idx"].to_numpy()
        own_counts = np.bincount(inside, minlength=len(cands))
        pop = _window_counts(hist_keys, item, ts, t0, start, end) - own_counts
        expo = _window_counts(cand_keys, item, ts, t0, start, end) - (1 if start <= 0 <= end else 0)
        out[f"pop_{name}"] = (pop * scale).astype(np.float32)
        out[f"expo_{name}"] = (expo * scale).astype(np.float32)
    return pl.DataFrame(out)


POP_WINDOWS = {
    "w12": (-12 * 3600, 12 * 3600),
    "w48": (-48 * 3600, 48 * 3600),
    "past24": (-24 * 3600, -1),
    "past48": (-48 * 3600, -1),
    "next24": (1, 24 * 3600),
}


def matched_popularity(cands: pl.DataFrame, events: pl.DataFrame, ref_feed_ts: np.ndarray) -> pl.DataFrame:
    """Popularity of each candidate's item in the histories of *reference* feeds (events: user,
    item, ts of reference feeds only) within time windows around the feed, own user excluded,
    per 1K reference feeds of the window. Using a reference set as sparse as val/test (~7K feeds
    a day: a 1/32 sample of train) gives train rows the same estimation noise as test rows, so a
    model cannot lean on precision that test features never have."""
    t0 = int(min(ref_feed_ts.min(), cands["ts"].min()))
    item, ts = cands["item"].to_numpy(), cands["ts"].to_numpy()
    keys = np.sort(_keys(events["item"].to_numpy(), events["ts"].to_numpy(), t0))
    ref_rel = np.sort(ref_feed_ts.astype(np.int64) - t0)
    rel = ts.astype(np.int64) - t0
    indexed = cands.select("user", "item", "ts").with_row_index("idx")
    pairs = indexed.filter(pl.col("user") != 0).select("user", "item").unique()
    own = (
        events.join(pairs, on=["user", "item"], how="semi")
        .join(indexed, on=["user", "item"], how="inner", suffix="_cand")
        .select("idx", (pl.col("ts") - pl.col("ts_cand")).alias("dt"))
    )
    out = {"chunk": cands["chunk"].to_numpy(), "row": cands["row"].to_numpy()}
    for name, (start, end) in POP_WINDOWS.items():
        feeds = np.searchsorted(ref_rel, rel + end, side="right") - np.searchsorted(ref_rel, rel + start, side="left")
        scale = 1e3 / np.maximum(feeds, 0.5 * np.median(feeds))
        inside = own.filter(pl.col("dt").is_between(start, end))["idx"].to_numpy()
        pop = _window_counts(keys, item, ts, t0, start, end) - np.bincount(inside, minlength=len(cands))
        out[f"pop3_{name}"] = (pop * scale).astype(np.float32)
    return pl.DataFrame(out)


def history_features(cands: pl.DataFrame, events: pl.DataFrame, n_feeds: int) -> pl.DataFrame:
    """B and C for candidates of one split given all history events of that split."""
    per_user_item = events.group_by("user", "item").agg(pl.len().alias("u_cnt"), pl.col("ts").max().alias("u_last_ts"))
    per_item = per_user_item.group_by("item").agg(pl.col("u_cnt").sum().alias("cnt"), pl.len().alias("users"))
    out = (
        cands.select("chunk", "row", "user", "item", "ts")
        .join(per_item, on="item", how="left")
        .join(per_user_item, on=["user", "item"], how="left")
    )
    own = pl.col("u_cnt").fill_null(0)
    anonymous = pl.col("user") == 0  # user 0 merges many people: never treat it as "the same user"
    scale = 1e4 / n_feeds
    return out.select(
        "chunk", "row",
        ((pl.col("cnt").fill_null(0) - pl.when(anonymous).then(0).otherwise(own)) * scale).cast(pl.Float32).alias("pop_hist"),
        ((pl.col("users").fill_null(0) - pl.when(anonymous | (own == 0)).then(0).otherwise(1)) * scale)
        .cast(pl.Float32).alias("pop_users"),
        (~anonymous & (pl.col("u_last_ts").fill_null(0) > pl.col("ts"))).cast(pl.Int8).alias("leak_later"),
    )
