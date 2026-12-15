"""E063, шаг 2. Похожи ли какие-то ленты train на val по составу кандидатов, и падает ли у них связь порядка показа с признаками.

  python -I pipeline/E063_composition.py

Признаки ленты (без позиций): длина, доля позитивов, средние и разброс f1-f5, доля разных категорий.
LightGBM учится отличать ленты train от лент val (кросс-фит по половинам), затем для лент train по
децилям P(val) сравниваем статистику порядка D из E063_random_feeds.py с нулём.
"""
import glob
import os
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "8")
import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "competition"
OUT = ROOT / "runs" / "063_random_feeds"
F = ["f1", "f2", "f3", "f4", "f5"]


def comp(split):
    fs = sorted(glob.glob(str(RAW / split / "impressions" / "part-*.parquet")))
    agg = [pl.col("feed_id"), pl.col("item_id").list.len().alias("n"),
           (pl.col("target").list.sum() / pl.col("item_id").list.len()).alias("prate"),
           (pl.col("category_id").list.n_unique() / pl.col("item_id").list.len()).alias("cat_div")]
    for c in F:
        agg += [pl.col(c).list.mean().alias(c + "_m"), pl.col(c).list.std().alias(c + "_s")]
    return pl.scan_parquet(fs).select(agg).collect()


tr = comp("train")
va = comp("val")
X = pl.concat([tr.drop("feed_id"), va.drop("feed_id")]).to_numpy()
y = np.r_[np.zeros(tr.height), np.ones(va.height)]
rng = np.random.default_rng(0)
fold = rng.integers(0, 2, len(y))
p = np.zeros(len(y))
for k in range(2):
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=63, subsample=0.5, subsample_freq=1,
                           scale_pos_weight=tr.height / va.height, verbose=-1, n_jobs=8)
    m.fit(X[fold != k], y[fold != k])
    p[fold == k] = m.predict_proba(X[fold == k])[:, 1]
print("AUC train против val по составу:", round(roc_auc_score(y, p), 4))
imp = sorted(zip(m.feature_importances_, tr.drop("feed_id").columns), reverse=True)
print("важность:", imp[:8])

d = pl.read_parquet(OUT / "feeds.parquet").select("feed_id", "n", *[f"rho_f{k}{s}" for k in (1, 3, 4, 5) for s in ("", "_null")])
sq = (pl.col("n") - 1).sqrt()


def D(s):
    return ((-pl.col("rho_f1" + s) - pl.col("rho_f3" + s) + pl.col("rho_f4" + s) - pl.col("rho_f5" + s)).fill_nan(0) * sq / 2)


t = tr.select("feed_id").with_columns(pl.Series("pval", p[: tr.height])).join(
    d.with_columns(D("").alias("D"), D("_null").alias("D0")).select("feed_id", "n", "D", "D0"), on="feed_id")
t = t.filter(pl.col("n") >= 10).with_columns(pl.col("pval").qcut(20, labels=[str(i) for i in range(20)]).alias("bin"))
res = t.group_by("bin").agg(pl.len(), pl.col("pval").mean().round(4), pl.col("D").mean().round(3), pl.col("D0").mean().round(3),
                            pl.col("n").median()).with_columns(pl.col("bin").cat.physical().cast(pl.Int32)).sort("bin")
print(res)
top = t.sort("pval", descending=True).head(30000)
print("верхние 30 000 лент train по P(val): D", round(top["D"].mean(), 3), "null", round(top["D0"].mean(), 3), "median n", top["n"].median())
res.write_csv(OUT / "composition_bins.csv")

# сохранить P(val) и состав лент train для разбора хвоста (analysis/E063_tail.py)
tr.with_columns(pl.Series("pval", p[: tr.height])).write_parquet(OUT / "train_comp.parquet")
va.with_columns(pl.Series("pval", p[tr.height:])).write_parquet(OUT / "val_comp.parquet")
