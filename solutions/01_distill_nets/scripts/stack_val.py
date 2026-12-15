"""Narrow second-level stacker on val: model scores + a few feed-context features.

    python -I scripts/stack_val.py runs/remote/nn-04 runs/remote/nn-02 ... --out runs/stack-01

Each run contributes its within-feed z-score; the context is feed size, history length,
anonymous flag and hour. A heavily regularized LightGBM ranker is trained with K-fold
over val feeds (out-of-fold NDCG is honest); test scores are averaged over folds.
--extra adds columns from row-aligned val/test feature files (e.g. data/features/{split}_c2.parquet).
"""

import json
from pathlib import Path

import click
import lightgbm as lgb
import numpy as np
import polars as pl

from avito import threads
from avito.io import Split
from avito.metric import ndcg_per_feed, paired_bootstrap
from avito.proxy import lb_proxy, lb_weights
from avito.submit import rank_scores, write_submission

PARAMS = {
    "objective": "lambdarank",
    "metric": "ndcg",
    "eval_at": [300],
    "learning_rate": 0.02,
    "num_leaves": 15,
    "min_data_in_leaf": 500,
    "feature_fraction": 0.9,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 10.0,
    "lambdarank_truncation_level": 300,
    "num_threads": threads(),
    "seed": 42,
    "verbose": -1,
}
CHECKPOINTS = [100, 200, 300, 500]


def zscores(feed: np.ndarray, score: np.ndarray) -> np.ndarray:
    s = pl.col("s")
    frame = pl.DataFrame({"feed": feed, "s": score})
    return frame.select(((s - s.mean().over("feed")) / (s.std().over("feed") + 1e-9)).alias("z"))["z"].to_numpy()


def frame_for(split: Split, runs: list[Path], name: str, extra: list[str], features_dir: Path) -> pl.DataFrame:
    feed = split.feed_index()
    sizes = np.diff(np.asarray(split.cand_off))
    msk = np.asarray(split.timestamp, dtype=np.int64) + 3 * 3600
    columns = {
        "feed": feed,
        "n_cand": np.repeat(sizes, sizes).astype(np.float32),
        "hist_len": np.repeat(np.diff(np.asarray(split.hist_off)), sizes).astype(np.float32),
        "anon": np.repeat(np.asarray(split.user_id) == 0, sizes).astype(np.float32),
        "hour": np.repeat((msk // 3600) % 24, sizes).astype(np.float32),
    }
    for run in runs:
        columns[f"z_{run.name}"] = zscores(feed, np.load(run / f"{name}_scores.npy")).astype(np.float32)
    frame = pl.DataFrame(columns)
    for spec in extra:
        frame = frame.hstack(pl.read_parquet(features_dir / f"{name}_{spec}.parquet"))
    return frame


@click.command()
@click.argument("runs", nargs=-1, type=click.Path(path_type=Path, exists=True))
@click.option("--val", "val_path", default="data/compact/val", show_default=True)
@click.option("--test", "test_path", default="data/compact/test", show_default=True)
@click.option("--sample", default="sample_submission.parquet", show_default=True)
@click.option("--features-dir", type=click.Path(path_type=Path), default="data/features", show_default=True)
@click.option("--extra", multiple=True, help="row-aligned feature file suffixes, e.g. c2")
@click.option("--compare", type=click.Path(path_type=Path, exists=True), help="run dir with val_ndcg_per_feed.npy")
@click.option("--out", type=click.Path(path_type=Path), required=True)
@click.option("--folds", default=5, show_default=True)
def main(runs, val_path, test_path, sample, features_dir, extra, compare, out: Path, folds):
    val_split, test_split = Split(val_path), Split(test_path)
    val = frame_for(val_split, list(runs), "val", list(extra), features_dir)
    test = frame_for(test_split, list(runs), "test", list(extra), features_dir)
    features = [c for c in val.columns if c != "feed"]
    off, target = np.asarray(val_split.cand_off), np.asarray(val_split.cand_target)
    fold_of_feed = np.random.default_rng(0).integers(0, folds, val_split.n_feeds)
    fold = fold_of_feed[val["feed"].to_numpy()]
    oof = {k: np.zeros(len(val)) for k in CHECKPOINTS}
    test_sum = {k: np.zeros(len(test)) for k in CHECKPOINTS}
    x_test = test.select(features).to_arrow()
    for k in range(folds):
        part = val.filter(pl.Series(fold != k))
        sizes = part.group_by("feed", maintain_order=True).len()["len"].to_numpy()
        data = lgb.Dataset(part.select(features).to_arrow(), label=target[fold != k], group=sizes)
        model = lgb.train(PARAMS, data, num_boost_round=max(CHECKPOINTS))
        held = fold == k
        x_held = val.filter(pl.Series(held)).select(features).to_arrow()
        for rounds in CHECKPOINTS:
            oof[rounds][held] = model.predict(x_held, num_iteration=rounds)
            test_sum[rounds] += model.predict(x_test, num_iteration=rounds)

    odd = np.arange(val_split.n_feeds) % 2 == 1
    weights = lb_weights(val_split, test_split)
    results = {}
    for rounds, scores in oof.items():
        per_feed = ndcg_per_feed(off, target, scores)
        results[rounds] = per_feed
        proxy = lb_proxy(per_feed, weights)
        print(f"{rounds} rounds: val {per_feed.mean():.5f} val_b {per_feed[odd].mean():.5f} "
              f"proxy public {proxy['public']:.4f} private {proxy['private']:.4f}", flush=True)
    best = max(results, key=lambda r: results[r].mean())
    if compare is not None:
        base = np.load(compare / "val_ndcg_per_feed.npy")
        print(f"stack ({best} rounds) vs {compare.name}:", json.dumps(paired_bootstrap(results[best], base)))

    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "val_scores.npy", oof[best])
    np.save(out / "val_ndcg_per_feed.npy", results[best])
    test_scores = test_sum[best] / folds
    np.save(out / "test_scores.npy", test_scores)
    test_off = np.asarray(test_split.cand_off)
    write_submission(np.repeat(np.asarray(test_split.feed_id), np.diff(test_off)), np.asarray(test_split.cand_item),
                     rank_scores(test_off, test_scores), out / "submission.parquet", Path(sample))
    (out / "run.json").write_text(json.dumps({"runs": [str(r) for r in runs], "extra": list(extra), "rounds": best,
                                              "val": results[best].mean(), "features": features}, indent=2) + "\n")


if __name__ == "__main__":
    main()
