"""The user's own past behaviour by category from train labels (invisible to the NN, which sees history events but no
contact labels): for each val / test candidate, the user's past contacts and exposures in the candidate's category.

    python -I scripts/build_user_cat.py --reference data/compact/train_000_063 ... --features-dir data/features_ucat

Only train feeds of the same user (all earlier than val and test) are used. Output: <features-dir>/<target>_ucat.parquet,
row-aligned with the target's candidates: ucat_contacts (log1p of the user's past contacts in the category),
ucat_share (share of the user's past contacts in the category), ucat_rate (smoothed contact rate of the user in the
category), ucat_has (the user has train feeds).
"""

from pathlib import Path

import click
import numpy as np
import polars as pl

from avito.io import Split


def user_category_stats(split: Split, users: np.ndarray) -> pl.DataFrame:
    off = np.asarray(split.cand_off)
    feed_user = np.asarray(split.user_id).astype(np.int64)
    keep_feed = np.isin(feed_user, users)
    rows = np.flatnonzero(np.repeat(keep_feed, np.diff(off)))
    feed = np.searchsorted(off, rows, side="right") - 1
    return (pl.DataFrame({"user": feed_user[feed], "cat": np.asarray(split.cand_cat).astype(np.int64)[rows],
                          "y": np.asarray(split.cand_target).astype(np.float64)[rows]})
            .group_by(["user", "cat"]).agg(pl.col("y").sum().alias("c"), pl.len().alias("n")))


@click.command()
@click.option("--reference", "reference_paths", multiple=True, required=True, type=click.Path(path_type=Path, exists=True))
@click.option("--val", "val_path", default="data/compact/val", show_default=True, type=click.Path(path_type=Path))
@click.option("--test", "test_path", default="data/compact/test", show_default=True, type=click.Path(path_type=Path))
@click.option("--features-dir", required=True, type=click.Path(path_type=Path))
def main(reference_paths, val_path: Path, test_path: Path, features_dir: Path):
    features_dir.mkdir(parents=True, exist_ok=True)
    val, test = Split(val_path), Split(test_path)
    users = np.unique(np.concatenate([np.asarray(val.user_id), np.asarray(test.user_id)]).astype(np.int64))
    users = users[users != 0]
    stats = None
    for path in reference_paths:
        s = user_category_stats(Split(path), users)
        stats = s if stats is None else pl.concat([stats, s]).group_by(["user", "cat"]).agg(pl.col("c").sum(), pl.col("n").sum())
        print(f"{path}: (user, category) pairs {stats.height}", flush=True)
    totals = stats.group_by("user").agg(pl.col("c").sum().alias("ct"), pl.col("n").sum().alias("nt"))
    for split in (val, test):
        off = np.asarray(split.cand_off)
        feed_user = np.repeat(np.asarray(split.user_id).astype(np.int64), np.diff(off))
        rows = pl.DataFrame({"row": np.arange(int(off[-1])), "user": feed_user,
                             "cat": np.asarray(split.cand_cat).astype(np.int64)})
        j = (rows.join(stats, on=["user", "cat"], how="left").join(totals, on="user", how="left").sort("row")
             .with_columns(pl.col("c", "n").fill_null(0)))
        has = j["nt"].is_not_null().to_numpy() & (feed_user != 0)
        c, n_, ct, nt = (j[k].fill_null(0).to_numpy().astype(np.float64) for k in ("c", "n", "ct", "nt"))
        out = pl.DataFrame({
            "ucat_contacts": np.log1p(c).astype(np.float32),
            "ucat_share": np.where(ct > 0, c / np.maximum(ct, 1), 0).astype(np.float32),
            "ucat_rate": np.where(has, (c + 0.02 * 5) / (n_ + 5), 0).astype(np.float32),
            "ucat_has": has.astype(np.float32),
        })
        target = features_dir / f"{split.path.name}_ucat.parquet"
        out.write_parquet(target)
        print(f"{target}: users with train feeds {has.mean() * 100:.1f}% of rows", flush=True)


if __name__ == "__main__":
    main()
