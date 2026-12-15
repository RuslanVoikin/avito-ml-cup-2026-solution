"""Distillation teacher that takes a privileged run's logits on the feeds with future events and a base teacher's
elsewhere (both z-scored within each feed), so a student differs from one distilled from the base teacher only there.

    python -I scripts/mix_teacher.py --split data/compact/train_000_063 ... --base runs/teacher2 \
        --override runs/nn-70-oof --future-dir data/future --out runs/teacher-pf
"""

import json
from pathlib import Path

import click
import numpy as np

from avito.io import Split


def feed_z(off: np.ndarray, x: np.ndarray) -> np.ndarray:
    feed = np.repeat(np.arange(len(off) - 1), np.diff(off))
    counts = np.maximum(np.diff(off), 1)
    centered = x - (np.bincount(feed, x, minlength=len(off) - 1) / counts)[feed]
    return centered / (np.sqrt(np.bincount(feed, centered ** 2, minlength=len(off) - 1) / counts)[feed] + 1e-9)


@click.command()
@click.option("--split", "splits", multiple=True, required=True, type=click.Path(path_type=Path, exists=True))
@click.option("--base", type=click.Path(path_type=Path, exists=True), required=True)
@click.option("--override", type=click.Path(path_type=Path, exists=True), required=True)
@click.option("--future-dir", type=click.Path(path_type=Path, exists=True), required=True)
@click.option("--out", type=click.Path(path_type=Path), required=True)
def main(splits, base: Path, override: Path, future_dir: Path, out: Path):
    out.mkdir(parents=True, exist_ok=False)
    for path in splits:
        split = Split(path)
        off = np.asarray(split.cand_off)
        name = f"{path.name}_scores.npy"
        mixed = feed_z(off, np.load(base / name).astype(np.float64))
        privileged = feed_z(off, np.load(override / name).astype(np.float64))
        has = np.diff(np.load(future_dir / path.name / "fut_off.npy")) > 0
        rows = np.repeat(has, np.diff(off))
        mixed[rows] = privileged[rows]
        np.save(out / name, mixed.astype(np.float32))
        print(json.dumps({"split": path.name, "feeds_with_future": int(has.sum()), "rows_overridden": int(rows.sum())}), flush=True)


if __name__ == "__main__":
    main()
