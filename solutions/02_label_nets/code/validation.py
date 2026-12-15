"""Local validation for Avito ML Cup 2026. The scheme itself is described in VALIDATION.md.

    python validation.py prepare                       # once: val labels, folds, day and leaderboard-like parts
    python validation.py score runs/x/val.parquet      # NDCG on val with segments
    python validation.py compare -b base.parquet -n new.parquet   # paired difference and a verdict
    python validation.py check runs/x/submission.parquet    # format check against sample_submission

Predictions are Parquet files with feed_id, item_id, score: one row per val candidate (the submission format).
The metric repeats the leaderboard: NDCG over all candidates of a feed, binary gains, log2 discounts,
pessimistic ties, a feed without positives counts as 1, unweighted mean over feeds.
"""

import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import click
import numpy as np
import polars as pl

DATA = Path(os.environ.get("AVITO_DATA", "/data/competition"))
CACHE = Path(os.environ.get("AVITO_VALIDATION", "/data/avito-validation"))
KEYS = ["feed_id", "item_id"]
N_FOLDS = 5
EARLY_SHARE = 0.3  # the leaderboard puts the first ~30% of test feeds by time into Public
MIN_SEGMENT = 100  # smaller segments are not reported
ACCEPT_Z = 2.0
# Which val feeds count (SCR1, 30.11): "lb" = the last feed of every KNOWN user - anonymous feeds (user_id 0) are not counted, as on
# the leaderboard (probe: an anonymous feed's row moved from place 8 to 1, Public unchanged); "all" = the rule used until
# 30.11, which also counted every anonymous feed. AVITO_SCORED=all reproduces the numbers of EXPERIMENTS.md rows before SCR1.
SCORED_RULE = os.environ.get("AVITO_SCORED", "lb")
assert SCORED_RULE in ("lb", "all"), SCORED_RULE

MSK = timezone(timedelta(hours=3))
DAY = pl.from_epoch(pl.col("timestamp").cast(pl.Int64) + 3 * 3600, time_unit="s").dt.date().alias("day")


def msk(day: str) -> int:
    """Unix time of midnight in Moscow, the time zone the split dates are given in."""
    return int(datetime.fromisoformat(day).replace(tzinfo=MSK).timestamp())


# Fit on train feeds with timestamp < cutoff. Train has days 06-14 and 17-19 September (15, 16 are absent).
#   full:  everything; val is 3 and 5 days after the last train day.
#   inner: days up to 17; days 18-19 stay as a holdout inside train (production order, with position bias).
#   stale: days up to 14; val is then 8 and 10 days ahead, like test (26-29) after the full train (7-10 days).
TRAIN_CUTOFFS = {"full": None, "inner": msk("2026-09-18"), "stale": msk("2026-09-15")}


def train_filter(mode: str) -> pl.Expr:
    """Polars filter on feeds for a fit mode, for example scan.filter(train_filter("stale"))."""
    cutoff = TRAIN_CUTOFFS[mode]
    return pl.lit(True) if cutoff is None else pl.col("timestamp") < cutoff


def inner_holdout_filter() -> pl.Expr:
    return pl.col("timestamp") >= TRAIN_CUTOFFS["inner"]


def impressions(split: str) -> pl.LazyFrame:
    return pl.scan_parquet(sorted((DATA / split / "impressions").glob("*.parquet")))


def fold_of(groups: np.ndarray) -> np.ndarray:
    """A fixed hash of the group key, so folds do not depend on row order or library versions."""
    mixed = groups.astype(np.int64).view(np.uint64) * np.uint64(0x9E3779B97F4A7C15)
    return ((mixed >> np.uint64(40)) % np.uint64(N_FOLDS)).astype(np.int8)


def val_feeds() -> pl.DataFrame:
    """One row per val feed: day, part (early/late), fold, group, sizes, scored. Built by `prepare`.

    `scored`: the leaderboard counts only the last feed of every user, because the history of a later
    feed gives away the clicks of an earlier one (COMPETITION.md). Anonymous feeds (user_id 0): not counted under
    SCORED_RULE "lb" (default since 30.11, SCR1), all counted under "all" (before).
    """
    feeds = pl.read_parquet(CACHE / "val_feeds.parquet")
    last = pl.col("timestamp") == pl.col("timestamp").max().over("user_id")
    known = pl.col("user_id") != 0
    return feeds.with_columns((known & last if SCORED_RULE == "lb" else ~known | last).alias("scored"))


def scored_ndcg(frame: pl.DataFrame) -> float:
    """Val NDCG as the leaderboard counts it: mean over the scored feeds only. Frame: feed_id, score, target."""
    scored = val_feeds().filter(pl.col("scored")).select("feed_id")
    return ndcg_per_feed(frame).join(scored, on="feed_id", how="semi")["ndcg"].mean()


def val_labels() -> pl.DataFrame:
    return pl.read_parquet(CACHE / "val_labels.parquet")


def ndcg_per_feed(frame: pl.DataFrame) -> pl.DataFrame:
    """NDCG of each feed from columns feed_id, score, target."""
    frame = frame.sort(["feed_id", "score", "target"], descending=[False, True, False])
    feeds = frame["feed_id"].to_numpy()
    target = frame["target"].to_numpy().astype(np.float64)
    starts = np.r_[0, np.flatnonzero(feeds[1:] != feeds[:-1]) + 1]
    sizes = np.diff(np.r_[starts, len(feeds)])
    place = np.arange(len(feeds)) - np.repeat(starts, sizes)
    gained = np.add.reduceat(target / np.log2(place + 2), starts)
    positives = np.add.reduceat(target, starts).astype(np.int64)
    ideal = np.r_[0.0, np.cumsum(1 / np.log2(np.arange(sizes.max()) + 2))][positives]
    value = np.where(positives > 0, gained / np.where(positives > 0, ideal, 1.0), 1.0)
    return pl.DataFrame({"feed_id": feeds[starts], "ndcg": value})


def read_predictions(path: Path, keys: pl.DataFrame, name: str = "predictions") -> pl.DataFrame:
    """Read feed_id, item_id, score and require exactly the given pairs with finite scores."""
    predicted = pl.read_parquet(path, columns=[*KEYS, "score"]).with_columns(pl.col("score").cast(pl.Float64))
    if predicted.height != keys.height:
        raise click.ClickException(f"{name}: {predicted.height} rows, expected {keys.height}")
    if predicted.select(KEYS).is_duplicated().any():
        raise click.ClickException(f"{name}: duplicate (feed_id, item_id) pairs")
    if predicted["score"].null_count() or not predicted["score"].is_finite().all():
        raise click.ClickException(f"{name}: null, NaN or infinite scores")
    joined = keys.join(predicted, on=KEYS, how="left")
    if joined["score"].null_count():
        raise click.ClickException(f"{name}: pairs do not match the expected ones")
    return joined


def tied_share(frame: pl.DataFrame) -> float:
    """Share of candidates that share a score with another candidate of the same feed."""
    return frame.select(pl.struct("feed_id", "score").is_duplicated().mean()).item()


def val_ndcg(path: Path) -> pl.DataFrame:
    """Per-feed NDCG of a val prediction file, joined with the feed table."""
    scored = read_predictions(path, val_labels(), str(path))
    ties = tied_share(scored)
    if ties > 0.001:
        click.echo(f"warning: {ties:.2%} of candidates have tied scores; ties rank positives last", err=True)
    return val_feeds().filter(pl.col("scored")).join(ndcg_per_feed(scored), on="feed_id", how="left", validate="1:1")


def mean_se(values: np.ndarray, groups: np.ndarray) -> tuple[float, float]:
    """Mean over feeds and its standard error with feeds of one user kept together."""
    mean = values.mean()
    _, index = np.unique(groups, return_inverse=True)
    sums = np.bincount(index, weights=values - mean)
    se = np.sqrt(len(sums) / (len(sums) - 1) * np.square(sums).sum()) / len(values)
    return float(mean), float(se)


SEGMENTS = {
    "day": pl.col("day").cast(pl.String),
    "part": pl.col("part"),
    "candidates": pl.col("candidates").cut([20, 100], labels=["5-20", "21-100", "101-300"]).cast(pl.String),
    "user": pl.when(pl.col("user_in_train")).then(pl.lit("in train")).otherwise(pl.lit("new")),
}


def report(table: pl.DataFrame, column: str) -> dict:
    """Mean and standard error of a per-feed column: overall and inside every segment."""
    result = {}
    stat = lambda part: dict(zip(("mean", "se"), mean_se(part[column].to_numpy(), part["group"].to_numpy())), feeds=part.height)
    result["all"] = stat(table)
    for name, expression in SEGMENTS.items():
        for (value,), part in table.with_columns(expression.alias("segment")).sort("segment").group_by("segment", maintain_order=True):
            if part.height >= MIN_SEGMENT:
                result[f"{name}={value}"] = stat(part)
    return result


def show(result: dict, signed: bool = False) -> None:
    for name, row in result.items():
        value = f"{row['mean']:+.5f}" if signed else f"{row['mean']:.5f}"
        click.echo(f"{name:22s} {value} ± {row['se']:.5f}   feeds {row['feeds']}")


def journal(record: dict) -> None:
    """Every look at val is logged: the more looks, the less a small gain on val means."""
    with (CACHE / "journal.jsonl").open("a") as file:
        file.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), **record}) + "\n")


def verdict(result: dict) -> str:
    """Accept only a gain of ACCEPT_Z standard errors that holds on each val day."""
    z = result["all"]["mean"] / result["all"]["se"] if result["all"]["se"] else 0.0
    days = [row["mean"] for name, row in result.items() if name.startswith("day=")]
    if z >= ACCEPT_Z and all(value > 0 for value in days):
        return "accept"
    if z >= ACCEPT_Z:
        return "unstable: the gain does not hold on every day"
    if z <= -ACCEPT_Z:
        return "worse"
    return "noise"


@click.group()
def main():
    """Validation for Avito ML Cup 2026."""


@main.command()
def prepare():
    """Build val labels and the feed table with days, leaderboard-like parts and user folds."""
    CACHE.mkdir(parents=True, exist_ok=True)
    feeds = (
        impressions("val")
        .select(
            "feed_id",
            "timestamp",
            "user_id",
            pl.col("item_id").list.len().alias("candidates"),
            pl.col("target").list.sum().cast(pl.Int32).alias("positives"),
            pl.col("history__item_id").list.len().alias("history"),
        )
        .with_columns(DAY)
        .collect()
        .sort("timestamp", "feed_id")
    )
    train_users = impressions("train").select("user_id").unique().collect()["user_id"]
    # user_id 0 is "unknown", not one person: such feeds are their own groups.
    group = pl.when(pl.col("user_id") != 0).then(pl.col("user_id").cast(pl.Int64)).otherwise(-pl.col("feed_id").cast(pl.Int64) - 1)
    boundary = feeds["timestamp"][int(feeds.height * EARLY_SHARE)]
    feeds = feeds.with_columns(
        group.alias("group"),
        pl.when(pl.col("timestamp") <= boundary).then(pl.lit("early")).otherwise(pl.lit("late")).alias("part"),
        ((pl.col("user_id") != 0) & pl.col("user_id").is_in(train_users)).alias("user_in_train"),
    )
    feeds = feeds.with_columns(pl.Series("fold", fold_of(feeds["group"].to_numpy())))
    labels = impressions("val").select("feed_id", "item_id", "target").explode("item_id", "target").collect()
    if labels.select(KEYS).is_duplicated().any():
        raise click.ClickException("val has duplicate (feed_id, item_id) pairs")
    feeds.write_parquet(CACHE / "val_feeds.parquet")
    labels.write_parquet(CACHE / "val_labels.parquet")
    click.echo(f"{feeds.height} feeds, {labels.height} candidates -> {CACHE}")
    click.echo(f"early part ends at {datetime.fromtimestamp(boundary, MSK):%d.%m %H:%M} MSK")
    for column in ("day", "part", "fold"):
        click.echo(feeds.group_by(column).agg(pl.len().alias("feeds"), pl.col("positives").sum()).sort(column))


@main.command()
@click.argument("predictions", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--tag", default="", help="Free text for the journal, for example the fit mode: full or stale.")
def score(predictions: Path, tag: str):
    """NDCG on val: overall and by day, leaderboard-like part, feed length and user novelty."""
    result = report(val_ndcg(predictions), "ndcg")
    show(result)
    journal({"command": "score", "predictions": str(predictions), "tag": tag, "ndcg": result["all"]["mean"]})


def seed_mean(paths: tuple[Path, ...]) -> pl.DataFrame:
    """Per-feed NDCG averaged over runs that differ only by seed: the expected quality of one run."""
    tables = [val_ndcg(path) for path in paths]
    return tables[0].with_columns(pl.Series("ndcg", np.mean([table["ndcg"].to_numpy() for table in tables], axis=0)))


@main.command()
@click.option("--base", "-b", multiple=True, required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--new", "-n", multiple=True, required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--tag", default="", help="Free text for the journal.")
def compare(base: tuple[Path, ...], new: tuple[Path, ...], tag: str):
    """Paired difference new - base on the same val feeds, with a verdict.

    Repeat -b and -n to pass several seeds of each side; their per-feed NDCG is averaged.
    """
    old, fresh = seed_mean(base), seed_mean(new)
    table = fresh.with_columns((fresh["ndcg"] - old["ndcg"]).alias("delta"))
    click.echo(f"base {old['ndcg'].mean():.5f} ({len(base)} runs)   new {fresh['ndcg'].mean():.5f} ({len(new)} runs)")
    result = report(table, "delta")
    show(result, signed=True)
    decision = verdict(result)
    z = result["all"]["mean"] / result["all"]["se"] if result["all"]["se"] else 0.0
    click.echo(f"z = {z:+.2f}   verdict: {decision}")
    record = {"command": "compare", "base": [str(path) for path in base], "new": [str(path) for path in new], "tag": tag}
    journal({**record, "verdict": decision, "delta": result["all"]["mean"], "se": result["all"]["se"], "ndcg": fresh["ndcg"].mean()})


@main.command()
@click.argument("submission", type=click.Path(exists=True, dir_okay=False, path_type=Path))
def check(submission: Path):
    """Check a test submission against sample_submission: pairs, types, finite scores, ties."""
    sample = pl.read_parquet(DATA / "sample_submission.parquet", columns=KEYS)
    scored = read_predictions(submission, sample, str(submission))
    schema = pl.read_parquet_schema(submission)
    expected = {"feed_id": pl.Int32, "item_id": pl.Int32, "score": pl.Float32}
    wrong = {name: str(schema[name]) for name, dtype in expected.items() if schema[name] != dtype}
    if wrong:
        raise click.ClickException(f"wrong column types {wrong}, expected int32, int32, float32")
    click.echo(f"ok: {scored.height} rows, tied candidates {tied_share(scored):.3%}")


if __name__ == "__main__":
    main()
