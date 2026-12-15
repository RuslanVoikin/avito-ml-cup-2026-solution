"""K-fold LightGBM on val feeds: how much do unbiased (shuffled) labels give?

    python -I scripts/cv_val.py --out runs/cv-val-feat
    python -I scripts/cv_val.py --out runs/cv-val-stack --add-score runs/lgb-e2-v2

Feeds are assigned to folds at random; every val feed gets an out-of-fold score.
NDCG is reported for several numbers of boosting rounds (no early stopping).
--add-score appends val_scores.npy of a train-side run as an extra feature.
"""

import json
import time
from pathlib import Path

import click
import lightgbm as lgb
import numpy as np
import polars as pl

from avito import threads
from avito.features import CATEGORICAL, feature_columns, load_features
from avito.io import Split
from avito.metric import ndcg_per_feed

PARAMS = {
    "objective": "lambdarank",
    "metric": "ndcg",
    "eval_at": [300],
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 10.0,
    "lambdarank_truncation_level": 300,
    "num_threads": threads(),
    "seed": 42,
    "verbose": -1,
}
CHECKPOINTS = [100, 200, 400, 800]


@click.command()
@click.option("--val", "val_path", default="data/compact/val", show_default=True)
@click.option("--out", type=click.Path(path_type=Path), required=True)
@click.option("--add-score", "score_runs", multiple=True, type=click.Path(path_type=Path))
@click.option("--no-features", is_flag=True, help="use only the added scores (+ category)")
@click.option("--folds", default=5, show_default=True)
@click.option("--drop", multiple=True)
def main(val_path, out: Path, score_runs, no_features, folds, drop):
    if out.exists():
        raise click.ClickException(f"{out} exists")
    started = time.time()
    val = load_features(val_path)
    features = ["cat"] if no_features else [f for f in feature_columns(val) if f not in drop]
    for run in score_runs:
        name = f"s_{run.name}"
        val = val.with_columns(pl.Series(name, np.load(run / "val_scores.npy"), dtype=pl.Float32))
        val = val.with_columns((pl.col(name) - pl.col(name).mean().over("feed")).alias(f"{name}_dm"))
        features += [name, f"{name}_dm"]

    cand_off = np.asarray(Split(val_path).cand_off)
    n_feeds = len(cand_off) - 1
    fold_of_feed = np.random.default_rng(0).integers(0, folds, n_feeds)
    fold = fold_of_feed[val["feed"].to_numpy()]
    oof = {k: np.zeros(len(val)) for k in CHECKPOINTS}
    for k in range(folds):
        train = val.filter(pl.Series(fold != k))
        sizes = train.group_by("feed", maintain_order=True).len()["len"].to_numpy()
        data = lgb.Dataset(
            train.select(features).to_arrow(), label=train["target"].to_numpy(), group=sizes,
            categorical_feature=[c for c in CATEGORICAL if c in features],
        )
        model = lgb.train(PARAMS, data, num_boost_round=max(CHECKPOINTS))
        held = fold == k
        x = val.filter(pl.Series(held)).select(features).to_arrow()
        for rounds in CHECKPOINTS:
            oof[rounds][held] = model.predict(x, num_iteration=rounds, num_threads=PARAMS["num_threads"])
        print(f"fold {k} done ({time.time() - started:.0f}s)", flush=True)

    target = val["target"].to_numpy()
    odd = np.arange(n_feeds) % 2 == 1
    metrics = {}
    for rounds, scores in oof.items():
        per_feed = ndcg_per_feed(cand_off, target, scores)
        metrics[rounds] = {"val": per_feed.mean(), "val_b": per_feed[odd].mean()}
        print(rounds, {k: round(v, 5) for k, v in metrics[rounds].items()}, flush=True)
    best = max(metrics, key=lambda r: metrics[r]["val"])
    out.mkdir(parents=True)
    np.save(out / "val_oof.npy", oof[best])
    np.save(out / "val_ndcg_per_feed.npy", ndcg_per_feed(cand_off, target, oof[best]))
    report = {"features": features, "params": PARAMS, "folds": folds, "metrics": metrics, "best_rounds": best,
              "added_scores": [str(r) for r in score_runs], "minutes": round((time.time() - started) / 60, 1)}
    (out / "run.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
