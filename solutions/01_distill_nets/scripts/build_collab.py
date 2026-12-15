"""Build collaborative features (avito.collab) for all train chunks, val and test.

    python -I scripts/build_collab.py --compact data/compact --out data/features

Writes <split>_c1.parquet next to the per-split feature caches, rows in the
candidate order of each converted split.
"""

import time
from pathlib import Path

import click
import polars as pl

from avito.collab import COLLAB_VERSION, candidates, history_events, history_features, item_features, item_stats_before, item_stats_total
from avito.io import Split


def write(frame: pl.DataFrame, path: Path):
    frame.sort("chunk", "row").drop("chunk", "row").write_parquet(path, compression="zstd")
    print(f"{path}: {frame.shape}", flush=True)


@click.command()
@click.option("--compact", type=click.Path(path_type=Path), default="data/compact", show_default=True)
@click.option("--out", type=click.Path(path_type=Path), default="data/features", show_default=True)
@click.option("--train-glob", default="train_*_*", show_default=True, help="train chunk directories inside --compact")
def main(compact: Path, out: Path, train_glob: str):
    started = time.time()
    out.mkdir(parents=True, exist_ok=True)
    train_dirs = sorted(compact.glob(train_glob))
    train_splits = [Split(d) for d in train_dirs]
    train = candidates(train_splits)
    prior = float(train["y"].mean())
    print(f"train candidates {train.shape}, prior ctr {prior:.4f} ({time.time() - started:.0f}s)", flush=True)

    stats = item_features(item_stats_before(train), prior)
    history = history_features(train, history_events(train_splits), sum(s.n_feeds for s in train_splits))
    train_features = stats.join(history, on=["chunk", "row"], how="inner")
    for number, directory in enumerate(train_dirs):
        write(train_features.filter(pl.col("chunk") == number), out / f"{directory.name}_{COLLAB_VERSION}.parquet")
    del stats, history, train_features
    print(f"train done ({time.time() - started:.0f}s)", flush=True)

    totals = item_stats_total(train)
    del train
    for name in ("val", "test"):
        split = Split(compact / name)
        cands = candidates([split])
        stats = item_features(cands.join(totals, on="item", how="left"), prior)
        history = history_features(cands, history_events([split]), split.n_feeds)
        write(stats.join(history, on=["chunk", "row"], how="inner"), out / f"{name}_{COLLAB_VERSION}.parquet")
    print(f"done ({time.time() - started:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
