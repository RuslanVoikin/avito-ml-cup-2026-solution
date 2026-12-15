"""Blend val/test scores of several runs by averaging within-feed z-scores.

    python -I scripts/blend.py runs/remote/nn-01 runs/remote/r1-c0-v2

Weights are searched on even val feeds (val_a) and reported on odd feeds (val_b),
then the chosen weights are applied to test scores if every run has them.
"""

import itertools
import json
from pathlib import Path

import click
import numpy as np
import polars as pl

from avito.io import Split
from avito.metric import ndcg_per_feed, paired_bootstrap
from avito.submit import rank_scores, write_submission


def feed_zscores(feed: np.ndarray, score: np.ndarray) -> np.ndarray:
    """Score -> z-score within its feed. Unlike within-feed ranks, sums of z-scores of
    different runs almost never tie (rank sums tied in 95% of feeds, and the metric
    puts negatives first among ties)."""
    frame = pl.DataFrame({"feed": feed, "s": score})
    s = pl.col("s")
    return frame.select(((s - s.mean().over("feed")) / (s.std().over("feed") + 1e-9)).alias("z"))["z"].to_numpy()


@click.command()
@click.argument("runs", nargs=-1, type=click.Path(path_type=Path, exists=True))
@click.option("--val", "val_path", default="data/compact/val", show_default=True)
@click.option("--step", default=0.1, show_default=True)
@click.option("--test", "test_path", default="data/compact/test", show_default=True)
@click.option("--sample", default="sample_submission.parquet", show_default=True)
@click.option("--out", type=click.Path(path_type=Path), help="write the blended test submission here")
@click.option("--method", type=click.Choice(["grid", "greedy", "groups"]), default="grid", show_default=True)
@click.option("--steps", default=40, show_default=True, help="greedy: models added (with replacement)")
@click.option("--second", multiple=True, type=click.Path(path_type=Path, exists=True),
              help="groups: runs of the second group; score = mean(first) + alpha * mean(second)")
def main(runs, val_path, step, test_path, sample, out, method, steps, second):
    val = Split(val_path)
    off, target, feed = np.asarray(val.cand_off), np.asarray(val.cand_target), val.feed_index()
    odd = np.arange(val.n_feeds) % 2 == 1
    first = len(runs)
    runs = [*runs, *second]
    ranks = [feed_zscores(feed, np.load(run / "val_scores.npy")) for run in runs]
    singles = [ndcg_per_feed(off, target, r) for r in ranks]
    for run, per_feed in zip(runs, singles):
        print(f"{run.name:24s} val {per_feed.mean():.5f}  val_a {per_feed[~odd].mean():.5f}  val_b {per_feed[odd].mean():.5f}")

    if method == "grid":
        grid = np.round(np.arange(0, 1 + 1e-9, step), 6)
        best = None
        for weights in itertools.product(grid, repeat=len(runs) - 1):
            last = 1 - sum(weights)
            if last < -1e-9:
                continue
            w = np.array([*weights, last])
            per_feed = ndcg_per_feed(off, target, sum(wi * r for wi, r in zip(w, ranks)))
            if best is None or per_feed[~odd].mean() > best[1][~odd].mean():
                best = (w, per_feed)
        w, per_feed = best
    elif method == "groups":
        # Two equal-weight groups and one mixing weight: few degrees of freedom, so it overfits val less.
        best = None
        for alpha in np.round(np.arange(0, 1.5 + 1e-9, step), 6):
            w = np.array([1 / first] * first + [alpha / max(len(second), 1)] * len(second))
            per_feed = ndcg_per_feed(off, target, sum(wi * r for wi, r in zip(w, ranks)))
            if best is None or per_feed[~odd].mean() > best[1][~odd].mean():
                best = (w, per_feed)
        w, per_feed = best
    else:
        # Ensemble selection with replacement (Caruana et al.): add the run that helps val_a most.
        counts, total = np.zeros(len(runs)), np.zeros(len(target))
        for _ in range(steps):
            trials = [ndcg_per_feed(off, target, total + r)[~odd].mean() for r in ranks]
            pick = int(np.argmax(trials))
            counts[pick] += 1
            total += ranks[pick]
        w = counts / counts.sum()
        per_feed = ndcg_per_feed(off, target, sum(wi * r for wi, r in zip(w, ranks)))
    print(f"best weights on val_a: {dict(zip([r.name for r in runs], np.round(w, 3)))}")
    print(f"blend: val {per_feed.mean():.5f}  val_a {per_feed[~odd].mean():.5f}  val_b {per_feed[odd].mean():.5f}")
    top = int(np.argmax([s.mean() for s in singles]))
    print(f"blend vs best single ({runs[top].name}) on val_b:", json.dumps(paired_bootstrap(per_feed[odd], singles[top][odd])))

    if out is not None:
        test = Split(test_path)
        test_off, test_feed = np.asarray(test.cand_off), test.feed_index()
        blended = sum(wi * feed_zscores(test_feed, np.load(run / "test_scores.npy")) for wi, run in zip(w, runs))
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "val_scores.npy", sum(wi * r for wi, r in zip(w, ranks)))
        np.save(out / "test_scores.npy", blended)
        np.save(out / "val_ndcg_per_feed.npy", per_feed)
        write_submission(
            np.repeat(np.asarray(test.feed_id), np.diff(test_off)), np.asarray(test.cand_item),
            rank_scores(test_off, blended), out / "submission.parquet", Path(sample),
        )
        report = {"runs": [str(r) for r in runs], "weights": w.tolist(), "val": per_feed.mean(),
                  "val_a": per_feed[~odd].mean(), "val_b": per_feed[odd].mean()}
        (out / "run.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"wrote {out / 'submission.parquet'}")


if __name__ == "__main__":
    main()
