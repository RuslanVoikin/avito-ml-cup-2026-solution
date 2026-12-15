"""Blend with fixed weights (no tuning): equal-weight NN group + alpha · equal-weight GBDT group, within-feed z-scores.

    python -I scripts/blend_fixed.py --nn runs/remote/nn-38 ... --gbdt runs/remote/lgb-c0123-c1n ... --alpha 0.2 --out runs/blend-11

The weights are chosen beforehand on both val halves (scripts/blend.py --method groups picks alpha on val_a, which
overfits with strong, correlated NNs). Writes the same files as blend.py (val / test scores, per-feed NDCG, run.json,
submission) for scripts/finalize_blend.py.
"""

import json
from pathlib import Path

import click
import numpy as np

from avito.io import Split
from avito.metric import ndcg_per_feed
from avito.submit import rank_scores, write_submission
import polars as pl


def feed_zscores(feed: np.ndarray, score: np.ndarray) -> np.ndarray:
    """Score -> z-score within its feed (as in scripts/blend.py)."""
    frame = pl.DataFrame({"feed": feed, "s": score})
    s = pl.col("s")
    return frame.select(((s - s.mean().over("feed")) / (s.std().over("feed") + 1e-9)).alias("z"))["z"].to_numpy()


def group(feed: np.ndarray, runs, name: str) -> np.ndarray:
    return np.mean([feed_zscores(feed, np.load(Path(r) / name)) for r in runs], axis=0)


@click.command()
@click.option("--nn", "nn_runs", multiple=True, required=True, type=click.Path(path_type=Path, exists=True))
@click.option("--gbdt", "gbdt_runs", multiple=True, type=click.Path(path_type=Path, exists=True))
@click.option("--alpha", default=0.2, show_default=True, help="weight of the GBDT group relative to the NN group")
@click.option("--gbdt-min-cands", default=0, show_default=True,
              help="GBDT group only in feeds with more candidates than this (short feeds: the strong NNs alone are better)")
@click.option("--gbdt-max-hist", default=0, show_default=True,
              help="if > 0: GBDT group only in feeds with fewer history events than this (2026-11-11: H < 20 = 5 %% of "
                   "feeds, +0.0002 val on both halves of two blend families)")
@click.option("--val", "val_path", default="data/compact/val", show_default=True)
@click.option("--test", "test_path", default="data/compact/test", show_default=True)
@click.option("--sample", default="sample_submission.parquet", show_default=True)
@click.option("--out", type=click.Path(path_type=Path), required=True)
def main(nn_runs, gbdt_runs, alpha, gbdt_min_cands, gbdt_max_hist, val_path, test_path, sample, out: Path):
    if out.exists():
        raise click.ClickException(f"{out} exists")
    val, test = Split(val_path), Split(test_path)
    scores = {}
    for split, name in ((val, "val_scores.npy"), (test, "test_scores.npy")):
        feed = split.feed_index()
        s = group(feed, nn_runs, name)
        if gbdt_runs:
            weight = np.where(np.diff(np.asarray(split.cand_off)) > gbdt_min_cands, alpha, 0.0)
            if gbdt_max_hist > 0:
                weight = np.where(np.diff(np.asarray(split.hist_off)) < gbdt_max_hist, weight, 0.0)
            weight = weight[feed]
            s = s + weight * group(feed, gbdt_runs, name)
        scores[name] = feed_zscores(feed, s)
    val_off, test_off = np.asarray(val.cand_off), np.asarray(test.cand_off)
    per_feed = ndcg_per_feed(val_off, np.asarray(val.cand_target), scores["val_scores.npy"])
    odd = np.arange(val.n_feeds) % 2 == 1
    out.mkdir(parents=True)
    np.save(out / "val_scores.npy", scores["val_scores.npy"])
    np.save(out / "test_scores.npy", scores["test_scores.npy"])
    np.save(out / "val_ndcg_per_feed.npy", per_feed)
    write_submission(
        np.repeat(np.asarray(test.feed_id), np.diff(test_off)), np.asarray(test.cand_item),
        rank_scores(test_off, scores["test_scores.npy"]), out / "submission.parquet", Path(sample),
    )
    report = {"nn": [str(r) for r in nn_runs], "gbdt": [str(r) for r in gbdt_runs], "alpha": alpha,
              "gbdt_min_cands": gbdt_min_cands, "gbdt_max_hist": gbdt_max_hist, "val": per_feed.mean(), "val_a": per_feed[~odd].mean(), "val_b": per_feed[odd].mean()}
    (out / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
