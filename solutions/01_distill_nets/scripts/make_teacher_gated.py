"""Label-gated ensemble teacher (CA-MKD, arXiv 2201.00007: per-sample teacher weights from each teacher's loss on the
ground truth): per feed, member m gets weight softmax_m(-CE_m / temp), CE_m = mean over the feed's positives of
-log softmax(z_m)[positive] (z_m = the member's within-feed z-scores); the teacher is sum_m w_m * z_m. Feeds without
positives keep equal weights.

    python -I scripts/make_teacher_gated.py --split data/compact/train_000_063 ... \
        --run runs/nn-57-tr ... --temp 0.5 --out runs/teacher3g

Each --run holds <chunk>_scores.npy for every --split (rescore_nn.py --score-split outputs).
"""
from pathlib import Path

import click
import numpy as np

from avito.io import Split


def feed_z(feed: np.ndarray, counts: np.ndarray, x: np.ndarray) -> np.ndarray:
    m = np.bincount(feed, x) / counts
    c = x - m[feed]
    return c / (np.sqrt(np.bincount(feed, c ** 2) / counts)[feed] + 1e-6)


def positive_ce(off: np.ndarray, feed: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Per feed: mean over positives of -log softmax(z)[positive]; NaN for feeds without positives."""
    mx = np.maximum.reduceat(z, off[:-1])
    lse = np.log(np.add.reduceat(np.exp(z - mx[feed]), off[:-1])) + mx
    npos = np.bincount(feed, y, minlength=len(off) - 1)
    ce = lse - np.bincount(feed, y * z, minlength=len(off) - 1) / np.maximum(npos, 1)
    return np.where(npos > 0, ce, np.nan)


@click.command()
@click.option("--split", "splits", multiple=True, required=True, type=click.Path(path_type=Path, exists=True))
@click.option("--run", "runs", multiple=True, required=True, type=click.Path(path_type=Path, exists=True))
@click.option("--temp", default=0.5, show_default=True, help="gating temperature on the members' positive CE")
@click.option("--out", type=click.Path(path_type=Path), required=True)
def main(splits, runs, temp, out):
    out.mkdir(parents=True, exist_ok=True)
    for path in splits:
        split = Split(path)
        off = np.asarray(split.cand_off)
        counts = np.diff(off)
        feed = np.repeat(np.arange(len(counts)), counts)
        y = np.asarray(split.cand_target).astype(np.float64)
        zs = np.stack([feed_z(feed, counts, np.load(run / f"{path.name}_scores.npy").astype(np.float64)) for run in runs])
        ce = np.stack([positive_ce(off, feed, y, z) for z in zs])          # [members, feeds]
        logits = np.where(np.isnan(ce), 0.0, -ce / temp)
        w = np.exp(logits - logits.max(0, keepdims=True))
        w /= w.sum(0, keepdims=True)                                         # equal weights where CE is NaN
        teacher = (w[:, feed] * zs).sum(0)
        np.save(out / f"{path.name}_scores.npy", teacher.astype(np.float32))
        top = np.bincount(w.argmax(0), minlength=len(runs)) / w.shape[1]
        print(path.name, "max weight mean %.3f" % w.max(0).mean(), "top member shares", np.round(top, 3).tolist(), flush=True)


if __name__ == "__main__":
    main()
