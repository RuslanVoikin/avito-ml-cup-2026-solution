"""Train a CatBoost YetiRank ranker on GPU with the same features and outputs as train_lgb.py.

    python -I scripts/train_catboost.py --train data/compact/train_000_063 --extra c1 \
        --drop leak_later --drop pop_users --drop pop_hist --out runs/cb-c0-nopop

Early stopping on even val feeds (val_a); odd feeds (val_b) stay untouched.

With --teacher DIR (NN logits per train chunk, <dir>/<chunk>_scores.npy) the loss is QuerySoftMax on soft targets
(1 - label_mix) * softmax(z(teacher) / T) + label_mix * target / positives per feed: listwise distillation of the NN
into the trees (RD-Suite's best ranking-distillation loss; CatBoost takes fractional group targets).
"""

import gc
import json
import time
from pathlib import Path

import click
import numpy as np
import polars as pl
from catboost import CatBoostRanker, Pool

from avito.features import CATEGORICAL, feature_columns, features_file, load_features
from avito.io import Split
from avito.metric import ndcg_per_feed
from avito.submit import rank_scores, write_submission


def pool(frame: pl.DataFrame, features: list[str], with_label: bool = True) -> Pool:
    data = frame.select(features).with_columns(pl.col(c).cast(pl.Int32) for c in CATEGORICAL if c in features).to_pandas()
    return Pool(
        data,
        label=frame["target"].to_numpy() if with_label else None,
        group_id=frame["feed"].to_numpy(),
        cat_features=[c for c in CATEGORICAL if c in features],
    )


@click.command()
@click.option("--train", "train_paths", multiple=True, required=True)
@click.option("--val", "val_path", default="data/compact/val", show_default=True)
@click.option("--test", "test_path", default="data/compact/test", show_default=True)
@click.option("--sample", default="sample_submission.parquet", show_default=True)
@click.option("--out", type=click.Path(path_type=Path), required=True)
@click.option("--extra", multiple=True)
@click.option("--drop", multiple=True)
@click.option("--iterations", default=4000, show_default=True)
@click.option("--lr", default=0.05, show_default=True)
@click.option("--depth", default=8, show_default=True)
@click.option("--teacher", "teacher_dir", type=click.Path(path_type=Path, exists=True),
              help="NN logits per train chunk: QuerySoftMax on soft teacher targets mixed with the labels")
@click.option("--teacher-temp", default=1.0, show_default=True, help="softmax temperature on the feed-z-scored teacher")
@click.option("--label-mix", default=0.3, show_default=True, help="share of the label distribution in the soft target")
@click.option("--gpu-ram-part", default=0.4, show_default=True)
def main(train_paths, val_path, test_path, sample, out: Path, extra, drop, iterations, lr, depth, teacher_dir,
         teacher_temp, label_mix, gpu_ram_part):
    if out.exists():
        raise click.ClickException(f"{out} exists")
    started = time.time()
    columns = pl.scan_parquet(features_file(train_paths[0])).collect_schema().names()
    for name in extra:
        columns += pl.scan_parquet(features_file(train_paths[0]).parent / f"{Path(train_paths[0]).name}_{name}.parquet").collect_schema().names()
    features = [f for f in feature_columns(columns) if f not in drop]

    chunks, offset = [], 0
    for path in train_paths:
        chunk = load_features(path, columns=["feed", "target", *features], extra=extra)
        if teacher_dir is not None:  # step by step: z per feed, exp(z / T) per feed, then the mixed distribution
            t = pl.col("t")
            chunk = chunk.with_columns(pl.Series("t", np.load(teacher_dir / f"{Path(path).name}_scores.npy")[: len(chunk)].astype(np.float64)))
            chunk = chunk.with_columns(((t - t.mean().over("feed")) / (t.std(ddof=0).over("feed") + 1e-6)).fill_nan(0.0).fill_null(0.0).alias("t"))
            chunk = chunk.with_columns(((t - t.max().over("feed")) / teacher_temp).exp().alias("t"))
            y = pl.col("target").cast(pl.Float64)
            soft = (1 - label_mix) * t / t.sum().over("feed") + label_mix * y / pl.max_horizontal(y.sum().over("feed"), pl.lit(1.0))
            chunk = chunk.with_columns(soft.alias("target")).drop("t")
        chunks.append(chunk.with_columns(pl.col("feed") + offset))
        offset += Split(path).n_feeds
    train = pl.concat(chunks)
    del chunks
    train_pool = pool(train, features)
    n_rows = len(train)
    del train
    gc.collect()

    val = load_features(val_path, extra=extra)
    val_a = val.filter(pl.col("feed") % 2 == 0)
    model = CatBoostRanker(
        loss_function="QuerySoftMax" if teacher_dir is not None else "YetiRank", eval_metric="NDCG:type=Base",
        iterations=iterations, learning_rate=lr, depth=depth,
        l2_leaf_reg=3, task_type="GPU", devices="0", od_type="Iter", od_wait=300, random_seed=42, verbose=200,
        metric_period=50, gpu_ram_part=gpu_ram_part,
        allow_writing_files=False,
    )
    model.fit(train_pool, eval_set=pool(val_a, features), use_best_model=True)
    out.mkdir(parents=True)
    model.save_model(str(out / "model.cbm"))

    cand_off, target = np.asarray(Split(val_path).cand_off), val["target"].to_numpy()
    val_scores = model.predict(pool(val, features, with_label=False))
    per_feed = ndcg_per_feed(cand_off, target, val_scores)
    odd = np.arange(len(cand_off) - 1) % 2 == 1
    metrics = {"val": per_feed.mean(), "val_b": per_feed[odd].mean(), "val_a": per_feed[~odd].mean()}
    print("nopos", {k: round(v, 5) for k, v in metrics.items()}, flush=True)
    np.save(out / "val_scores.npy", val_scores)
    np.save(out / "val_ndcg_per_feed.npy", per_feed)

    test = load_features(test_path, extra=extra)
    test_scores = model.predict(pool(test, features, with_label=False))
    np.save(out / "test_scores.npy", test_scores)
    test_off = np.asarray(Split(test_path).cand_off)
    write_submission(test["feed_id"].to_numpy(), test["item_id"].to_numpy(), rank_scores(test_off, test_scores),
                     out / "submission.parquet", Path(sample))
    report = {"train": list(train_paths), "extra": list(extra), "drop": list(drop), "train_rows": n_rows,
              "features": features, "iterations": model.tree_count_, "lr": lr, "depth": depth, "metrics": metrics,
              "teacher": str(teacher_dir) if teacher_dir else None, "teacher_temp": teacher_temp, "label_mix": label_mix,
              "minutes": round((time.time() - started) / 60, 1)}
    (out / "run.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
