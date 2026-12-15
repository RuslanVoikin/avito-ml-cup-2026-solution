"""Train a LightGBM ranker on a converted train split, evaluate on val, score test.

    python -I scripts/train_lgb.py --train data/compact/train16 --out runs/lgb-e1

Val feeds are split by parity: even feeds drive early stopping, odd feeds give an
untouched estimate ("val_b"). With --pos the train position is a feature and
val/test are scored at several constant positions.
"""

import gc
import json
import time
from pathlib import Path

import click
import lightgbm as lgb
import numpy as np
import polars as pl

from avito import threads
from avito.features import BASELINE_FEATURES, CATEGORICAL, feature_columns, features_file, load_features
from avito.io import Split
from avito.metric import ndcg_per_feed
from avito.submit import rank_scores, write_submission

PARAMS = {
    "objective": "lambdarank",
    "metric": "ndcg",
    "eval_at": [300],
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 10.0,
    "lambdarank_truncation_level": 300,
    "max_bin": 255,
    "num_threads": threads(),
    "seed": 42,
    "verbose": -1,
}
POS_VALUES = [0, 10, 30, 100]


def dataset(frame: pl.DataFrame, features: list[str], reference=None, init_score=None) -> lgb.Dataset:
    sizes = frame.group_by("feed", maintain_order=True).len()["len"].to_numpy()
    return lgb.Dataset(
        frame.select(features).to_arrow(),
        label=frame["target"].to_numpy(),
        group=sizes,
        init_score=init_score,
        categorical_feature=[c for c in CATEGORICAL if c in features],
        reference=reference,
        free_raw_data=True,
    )


def feed_z(feed: pl.Series, scores: np.ndarray) -> np.ndarray:
    """Within-feed z-scores (population std, as make_teacher.py); single-candidate feeds get 0."""
    frame = pl.DataFrame({"feed": feed, "t": scores.astype(np.float64)})
    z = (pl.col("t") - pl.col("t").mean().over("feed")) / (pl.col("t").std(ddof=0).over("feed") + 1e-6)
    return frame.select(z.fill_null(0.0).fill_nan(0.0).alias("z"))["z"].to_numpy()


def score(model: lgb.Booster, frame: pl.DataFrame, features: list[str], pos: int | None) -> np.ndarray:
    if pos is not None:
        frame = frame.with_columns(pl.lit(pos, dtype=pl.Int16).alias("pos"))
    return model.predict(frame.select(features).to_arrow(), num_threads=PARAMS["num_threads"])


@click.command()
@click.option("--train", "train_paths", multiple=True, default=["data/compact/train16"], show_default=True)
@click.option("--val", "val_path", default="data/compact/val", show_default=True)
@click.option("--test", "test_path", default="data/compact/test", show_default=True)
@click.option("--sample", default="sample_submission.parquet", show_default=True)
@click.option("--out", type=click.Path(path_type=Path), required=True)
@click.option("--features", "feature_set", type=click.Choice(["all", "baseline"]), default="all", show_default=True)
@click.option("--objective", default="lambdarank", show_default=True)
@click.option("--pos/--no-pos", "use_pos", default=False, show_default=True)
@click.option("--rounds", default=3000, show_default=True)
@click.option("--lr", default=0.05, show_default=True)
@click.option("--train-frac", default=1.0, show_default=True, help="use only the first fraction of train feeds")
@click.option("--drop", multiple=True, help="feature columns to exclude")
@click.option("--param", "overrides", multiple=True, help="LightGBM override key=value, value parsed as JSON if possible")
@click.option("--extra", multiple=True, help="extra row-aligned feature files to add, e.g. c1")
@click.option("--nuisance", multiple=True, help="train-only features, set to 0 for val/test (e.g. leak_later)")
@click.option("--teacher", "teacher_dir", type=click.Path(path_type=Path, exists=True),
              help="NN teacher logits per train chunk (<dir>/<chunk>_scores.npy): train on teacher_mix * z(teacher) + "
                   "label_mix * target with an L2 objective (RankFormer-style distillation of the NN into the GBDT)")
@click.option("--teacher-mix", default=1.0, show_default=True)
@click.option("--label-mix", default=1.0, show_default=True)
@click.option("--init-teacher", "init_dir", type=click.Path(path_type=Path, exists=True),
              help="boost from an NN: init_score = init_scale * z(NN score) per feed, read from <dir>/<chunk>_scores.npy "
                   "for every train chunk and <dir>/val_scores.npy, <dir>/test_scores.npy; the trees learn corrections "
                   "of the NN (tree-only parts are saved as val_trees.npy / test_trees.npy)")
@click.option("--init-scale", default=1.0, show_default=True)
def main(
    train_paths, val_path, test_path, sample, out: Path, feature_set, objective, use_pos, rounds, lr,
    train_frac, drop, overrides, extra, nuisance, teacher_dir, teacher_mix, label_mix, init_dir, init_scale,
):
    if out.exists():
        raise click.ClickException(f"{out} exists")
    started = time.time()
    if teacher_dir is not None:
        objective = "regression"  # soft targets: z-scored teacher logits plus the labels
    params = {**PARAMS, "objective": objective, "learning_rate": lr}
    if objective == "binary":
        params |= {"metric": ["ndcg", "binary_logloss"]}
    for override in overrides:
        key, value = override.split("=", 1)
        try:
            params[key] = json.loads(value)
        except json.JSONDecodeError:
            params[key] = value

    # Only the needed columns of the needed feeds; the raw frame is freed once binned.
    columns = pl.scan_parquet(features_file(train_paths[0])).collect_schema().names()
    for name in extra:
        columns += pl.scan_parquet(features_file(train_paths[0]).parent / f"{Path(train_paths[0]).name}_{name}.parquet").collect_schema().names()
    features = BASELINE_FEATURES if feature_set == "baseline" else feature_columns(columns)
    features = [f for f in features if f not in drop]
    if use_pos:
        features = [*features, "pos"]
    chunks, inits, offset = [], [], 0
    for path in train_paths:  # feed numbers restart in every chunk: shift them apart
        n_feeds = Split(path).n_feeds
        max_feed = int(n_feeds * train_frac) if train_frac < 1.0 else None
        chunk = load_features(path, columns=["feed", "target", *features], max_feed=max_feed, extra=extra)
        if init_dir is not None:
            inits.append(init_scale * feed_z(chunk["feed"], np.load(init_dir / f"{Path(path).name}_scores.npy")[: len(chunk)]))
        if teacher_dir is not None:
            t = np.load(teacher_dir / f"{Path(path).name}_scores.npy")[: len(chunk)].astype(np.float64)
            z = (pl.DataFrame({"feed": chunk["feed"], "t": t})
                 .select(((pl.col("t") - pl.col("t").mean().over("feed")) / (pl.col("t").std().over("feed") + 1e-6)).alias("z"))["z"])
            chunk = chunk.with_columns((teacher_mix * z + label_mix * pl.col("target").cast(pl.Float64)).alias("target"))
        chunks.append(chunk.with_columns(pl.col("feed") + offset))
        offset += n_feeds
    train = pl.concat(chunks)
    del chunks
    n_train_rows, n_train_feeds = len(train), train["feed"].n_unique()
    train_set = dataset(train, features, init_score=np.concatenate(inits) if inits else None).construct()
    del train, inits
    gc.collect()

    # Nuisance features explain train labels only: they are zero wherever we predict.
    val = load_features(val_path, extra=extra).with_columns(pl.col(c) * 0 for c in nuisance)
    val_init = None if init_dir is None else init_scale * feed_z(val["feed"], np.load(init_dir / "val_scores.npy"))
    val_a = val.filter(pl.col("feed") % 2 == 0)
    if use_pos:
        val_a = val_a.with_columns(pl.lit(0, dtype=pl.Int16).alias("pos"))
    valid_set = dataset(val_a, features, reference=train_set,
                        init_score=None if val_init is None else val_init[(val["feed"] % 2 == 0).to_numpy()])

    feval = None
    if teacher_dir is not None:  # soft labels: LightGBM's ndcg metric needs integer labels, so score val_a ourselves
        params["metric"] = "None"
        va_sizes = val_a.group_by("feed", maintain_order=True).len()["len"].to_numpy()
        va_off, va_target = np.r_[0, np.cumsum(va_sizes)], val_a["target"].to_numpy()
        feval = lambda preds, _: ("ndcg_val_a", float(ndcg_per_feed(va_off, va_target, preds).mean()), True)
    model = lgb.train(
        params, train_set, num_boost_round=rounds, valid_sets=[valid_set], valid_names=["val_a"], feval=feval,
        callbacks=[lgb.early_stopping(200, first_metric_only=True, verbose=False), lgb.log_evaluation(100)],
    )
    out.mkdir(parents=True)
    model.save_model(out / "model.txt", num_iteration=model.best_iteration)

    cand_off = np.asarray(Split(val_path).cand_off)
    target = val["target"].to_numpy()
    feeds_b = np.arange(len(cand_off) - 1) % 2 == 1
    metrics, val_scores = {}, {}
    for pos in POS_VALUES if use_pos else [None]:
        s = score(model, val, features, pos)
        if val_init is not None:
            np.save(out / "val_trees.npy", s)
            s = s + val_init
        per_feed = ndcg_per_feed(cand_off, target, s)
        key = "nopos" if pos is None else f"pos{pos}"
        metrics[key] = {"val": per_feed.mean(), "val_b": per_feed[feeds_b].mean(), "val_a": per_feed[~feeds_b].mean()}
        val_scores[key] = s
        print(key, {k: round(v, 5) for k, v in metrics[key].items()})
    best = max(metrics, key=lambda k: metrics[k]["val"])
    np.save(out / "val_scores.npy", val_scores[best])
    np.save(out / "val_ndcg_per_feed.npy", ndcg_per_feed(cand_off, target, val_scores[best]))
    del val

    test = load_features(test_path, extra=extra).with_columns(pl.col(c) * 0 for c in nuisance)
    test_pos = None if best == "nopos" else int(best[3:])
    test_scores = score(model, test, features, test_pos)
    if init_dir is not None:
        np.save(out / "test_trees.npy", test_scores)
        test_scores = test_scores + init_scale * feed_z(test["feed"], np.load(init_dir / "test_scores.npy"))
    np.save(out / "test_scores.npy", test_scores)
    test_off = np.asarray(Split(test_path).cand_off)
    final = rank_scores(test_off, test_scores, secondary=test["hs_max10"].fill_nan(-2).fill_null(-2).to_numpy())
    write_submission(test["feed_id"].to_numpy(), test["item_id"].to_numpy(), final, out / "submission.parquet", Path(sample))

    importance = sorted(zip(features, model.feature_importance("gain").tolist()), key=lambda x: -x[1])
    report = {
        "train": list(train_paths), "extra": list(extra), "nuisance": list(nuisance), "train_rows": n_train_rows, "train_feeds": n_train_feeds,
        "teacher": str(teacher_dir) if teacher_dir else None, "teacher_mix": teacher_mix, "label_mix": label_mix,
        "init_teacher": str(init_dir) if init_dir else None, "init_scale": init_scale,
        "features": features, "params": params, "best_iteration": model.best_iteration,
        "metrics": metrics, "best": best, "minutes": round((time.time() - started) / 60, 1),
        "importance_gain": importance[:40],
    }
    (out / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("best_iteration", "metrics", "best", "minutes")}, indent=2))


if __name__ == "__main__":
    main()
