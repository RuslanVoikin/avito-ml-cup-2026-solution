"""Build density-matched window popularity (avito.collab.matched_popularity) as <split>_c3.parquet.

    python -I scripts/build_popularity.py --compact data/compact --out data/features --train-rate 0.03125

Reference feeds: a random --train-rate share of train feeds (≈ val/test density of ~7K feeds a day),
all val feeds for val, all test feeds for test. Adds within-feed popularity ranks (scale-free).
"""

import time
from pathlib import Path

import click
import numpy as np
import polars as pl

from avito.collab import POP_WINDOWS, candidates, matched_popularity
from avito.io import Split


def reference_events(splits: list[Split], keep: list[np.ndarray]) -> tuple[pl.DataFrame, np.ndarray]:
    """History events (user, item, feed ts) of the kept feeds, and the kept feeds' timestamps."""
    frames, stamps = [], []
    for split, mask in zip(splits, keep):
        sizes = np.diff(np.asarray(split.hist_off))
        rows = np.repeat(mask, sizes)
        frames.append(pl.DataFrame({
            "user": np.repeat(np.asarray(split.user_id), sizes)[rows],
            "item": np.asarray(split.hist_item)[rows],
            "ts": np.repeat(np.asarray(split.timestamp), sizes)[rows],
        }))
        stamps.append(np.asarray(split.timestamp)[mask])
    return pl.concat(frames), np.concatenate(stamps)


def build(splits, names, keep, out: Path, started: float):
    cands = candidates(splits)
    events, ref_ts = reference_events(splits, keep)
    features = matched_popularity(cands, events, ref_ts)
    feed = np.concatenate([s.feed_index() + offset for s, offset in zip(splits, np.cumsum([0] + [s.n_feeds for s in splits[:-1]]))])
    features = features.with_columns(pl.Series("feed", feed))
    rank = [
        (pl.col(f"pop3_{w}").rank("average").over("feed") / pl.len().over("feed")).cast(pl.Float32).alias(f"pop3_{w}_rk")
        for w in ("w48", "past48")
    ]
    features = features.with_columns(rank).drop("feed")
    for number, name in enumerate(names):
        part = features.filter(pl.col("chunk") == number).sort("row").drop("chunk", "row")
        part.write_parquet(out / f"{name}_c3.parquet", compression="zstd")
        print(f"{name}_c3: {part.shape} ({time.time() - started:.0f}s)", flush=True)


@click.command()
@click.option("--compact", type=click.Path(path_type=Path), default="data/compact", show_default=True)
@click.option("--out", type=click.Path(path_type=Path), default="data/features", show_default=True)
@click.option("--train-glob", default="train_*_*", show_default=True)
@click.option("--train-rate", default=1 / 32, show_default=True, help="share of train feeds used as reference")
def main(compact: Path, out: Path, train_glob: str, train_rate: float):
    started = time.time()
    rng = np.random.default_rng(0)
    train = [Split(d) for d in sorted(compact.glob(train_glob))]
    build(train, [d.name for d in sorted(compact.glob(train_glob))], [rng.random(s.n_feeds) < train_rate for s in train],
          out, started)
    for name in ("val", "test"):
        split = Split(compact / name)
        build([split], [name], [np.ones(split.n_feeds, bool)], out, started)
    print("windows:", list(POP_WINDOWS), flush=True)


if __name__ == "__main__":
    main()
