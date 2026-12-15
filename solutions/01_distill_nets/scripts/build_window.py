"""Build time-window popularity/exposure features (avito.collab.window_features) as <split>_c2.parquet.

    python -I scripts/build_window.py --compact data/compact --out data/features

Train chunks are processed together (windows cross chunk boundaries); val and test alone.
"""

import time
from pathlib import Path

import click
import numpy as np
import polars as pl

from avito.collab import candidates, history_events, window_features
from avito.io import Split


def build(splits: list[Split], names: list[str], out: Path, started: float):
    cands = candidates(splits)
    feed_ts = np.concatenate([np.asarray(s.timestamp) for s in splits])
    features = window_features(cands, history_events(splits), feed_ts)
    for number, name in enumerate(names):
        part = features.filter(pl.col("chunk") == number).sort("row").drop("chunk", "row")
        part.write_parquet(out / f"{name}_c2.parquet", compression="zstd")
        print(f"{name}_c2: {part.shape} ({time.time() - started:.0f}s)", flush=True)


@click.command()
@click.option("--compact", type=click.Path(path_type=Path), default="data/compact", show_default=True)
@click.option("--out", type=click.Path(path_type=Path), default="data/features", show_default=True)
@click.option("--train-glob", default="train_*_*", show_default=True)
def main(compact: Path, out: Path, train_glob: str):
    started = time.time()
    train_dirs = sorted(compact.glob(train_glob))
    build([Split(d) for d in train_dirs], [d.name for d in train_dirs], out, started)
    for name in ("val", "test"):
        build([Split(compact / name)], [name], out, started)


if __name__ == "__main__":
    main()
