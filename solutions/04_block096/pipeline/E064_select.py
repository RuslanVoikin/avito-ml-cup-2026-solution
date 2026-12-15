"""E064, шаг 1. Честный отбор случайных лент train: классификатор состава против одного дня val, апостериорная вероятность случайного порядка.

  python -I pipeline/E064_select.py

Половины val по московскому дню: A = 22.09, B = 24.09 (21 и 23 по UTC — это хвосты тех же дней).
Для половины h классификатор учится отличать ленты train от лент val дня h (кросс-фит по двум фолдам всех строк, как в E063),
ленты другого дня он не видит; модели потом оцениваются на другом дне. Варианты: full (признаки E063 с долей позитивов)
и nolab (без доли позитивов, только признаки без меток).

Апостериорная вероятность случайного порядка ленты (n >= 10, D не вырожден):
  post = pi(клетка P(val)) f0(D | n) / (pi f0 + (1 - pi) f1(D | n)),
  f0 — плотность D после перестановки (D0 из E063) у лент той же клетки длины, f1 — плотность D у лент с P(val) < 0.1 той же длины,
  pi — доля случайных в клетке по P(val) (20 квантилей), оценка EM (как смесь в E063_mixture.py, но по каждой клетке).
Выход: runs/064_random_train/select.parquet (feed_id, n, D, npos, pval_*, post_*), лог в stdout.
"""
import glob
import os
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "5")
import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "competition"
E063 = ROOT / "runs" / "063_random_feeds"
OUT = ROOT / "runs" / "064_random_train"
F = ["f1", "f2", "f3", "f4", "f5"]
GRID = np.arange(-8, 10.01, 0.2)


def val_comp():
    fs = sorted(glob.glob(str(RAW / "val" / "impressions" / "part-*.parquet")))
    agg = [pl.col("feed_id"), pl.col("timestamp"), pl.col("item_id").list.len().alias("n"),
           (pl.col("target").list.sum() / pl.col("item_id").list.len()).alias("prate"),
           (pl.col("category_id").list.n_unique() / pl.col("item_id").list.len()).alias("cat_div")]
    for c in F:
        agg += [pl.col(c).list.mean().alias(c + "_m"), pl.col(c).list.std().alias(c + "_s")]
    v = pl.scan_parquet(fs).select(agg).collect()
    return v.with_columns(pl.from_epoch(pl.col("timestamp") + 3 * 3600).dt.day().alias("day"))


def classify(tr, va_h, va_other, cols, seed=0):
    """Кросс-фит по двум фолдам отдельно для лент train и лент val дня h. Без scale_pos_weight и с крупными листьями:
    при весе позитивов ×440 и 63 листьях классификатор запоминает 3.7 тыс. лент val (AUC вне фолда 0.66 против 0.88)."""
    Xt, Xv, Xo = tr.select(cols).to_numpy(), va_h.select(cols).to_numpy(), va_other.select(cols).to_numpy()
    ft = np.random.default_rng(seed).integers(0, 2, len(Xt))
    fv = np.random.default_rng(seed + 1).integers(0, 2, len(Xv))
    p, pv, po = np.zeros(len(Xt)), np.zeros(len(Xv)), np.zeros(len(Xo))
    for k in range(2):
        X = np.r_[Xt[ft != k], Xv[fv != k]]
        y = np.r_[np.zeros((ft != k).sum()), np.ones((fv != k).sum())]
        m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=500, subsample=0.5, subsample_freq=1,
                               verbose=-1, n_jobs=5, random_state=seed)
        m.fit(X, y)
        p[ft == k] = m.predict_proba(Xt[ft == k])[:, 1]
        pv[fv == k] = m.predict_proba(Xv[fv == k])[:, 1]
        po += m.predict_proba(Xo)[:, 1] / 2
    auc_oof = roc_auc_score(np.r_[np.zeros(len(p)), np.ones(len(pv))], np.r_[p, pv])
    # другой день против тех же лент train (их оценки вне фолда): ленты этого дня классификатор не видел
    auc_other = roc_auc_score(np.r_[np.zeros(len(p)), np.ones(len(po))], np.r_[p, po])
    return p, po, auc_oof, auc_other


def density(x, edges):
    h = np.histogram(np.clip(x, GRID[0], GRID[-1]), bins=edges)[0].astype(np.float64) + 0.5
    k = np.exp(-0.5 * (np.arange(-5, 6) / 2.0) ** 2)
    h = np.convolve(h, k / k.sum(), mode="same")
    return h / h.sum() / np.diff(edges)


def posterior(t, pcol):
    """t: ленты n >= 10 с D, D0, n, pcol. Возвращает post и pi по клеткам."""
    edges = np.r_[GRID - 0.1, GRID[-1] + 0.1]
    nq = np.quantile(t["n"].to_numpy(), np.linspace(0, 1, 11))
    nb = np.clip(np.searchsorted(nq[1:-1], t["n"].to_numpy(), side="right"), 0, 9)
    D, D0, pv = t["D"].to_numpy(), t["D0"].to_numpy(), t[pcol].to_numpy()
    ib = np.clip(np.digitize(np.clip(D, GRID[0], GRID[-1]), edges) - 1, 0, len(GRID) - 1)
    f0, f1 = np.zeros(len(t)), np.zeros(len(t))
    for b in range(10):
        m = nb == b
        d0 = density(D0[m], edges)
        d1 = density(D[m & (pv < 0.1)], edges)
        f0[m], f1[m] = d0[ib[m]], d1[ib[m]]
    pb = np.minimum((np.argsort(np.argsort(pv, kind="stable")) * 20) // len(pv), 19)  # клетки по рангу: у квантилей бывают повторы
    pi = np.full(20, 0.1)
    for _ in range(200):
        pr = pi[pb]
        post = pr * f0 / (pr * f0 + (1 - pr) * f1)
        new = np.bincount(pb, post, 20) / np.maximum(np.bincount(pb, minlength=20), 1)
        if np.abs(new - pi).max() < 1e-6:
            break
        pi = new
    return post, pi, pb, f0 / f1


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tr = pl.read_parquet(E063 / "train_comp.parquet").drop("pval")
    va = val_comp()
    print("val по дням (МСК):", va["day"].value_counts().sort("day").rows(), flush=True)
    cols_full = [c for c in tr.columns if c != "feed_id"]
    cols_nolab = [c for c in cols_full if c != "prate"]
    sq = (pl.col("n") - 1).sqrt()
    Dx = lambda s: ((-pl.col("rho_f1" + s) - pl.col("rho_f3" + s) + pl.col("rho_f4" + s) - pl.col("rho_f5" + s)).fill_nan(0) * sq / 2)  # noqa: E731
    # D вырожден, если какой-то из f1, f3, f4, f5 постоянен в ленте (rho = NaN заменяется нулём): такие ленты (2%) исключены
    deg = pl.any_horizontal([pl.col(f"rho_f{k}").is_nan() | pl.col(f"rho_f{k}").is_null() for k in (1, 3, 4, 5)])
    st = pl.read_parquet(E063 / "feeds.parquet").with_columns(Dx("").alias("D"), Dx("_null").alias("D0"), deg.alias("deg")).select("feed_id", "D", "D0", "npos", "deg")
    res = tr.select("feed_id", "n", "prate").join(st, on="feed_id", how="left", maintain_order="left")
    halves = {"A": 22, "B": 24}
    for h, day in halves.items():
        vh, vo = va.filter(pl.col("day") == day), va.filter(pl.col("day") != day)
        for var, cols in (("full", cols_full), ("nolab", cols_nolab)):
            p, po, a1, a2 = classify(tr, vh, vo, cols)
            res = res.with_columns(pl.Series(f"pval_{h}_{var}", p))
            print(f"[{h} {var}] AUC train против val дня {day} (вне фолда) {a1:.4f}; против другого дня val {a2:.4f}; "
                  f"P(val) другого дня медиана {np.median(po):.3f}", flush=True)
    t = res.filter((pl.col("n") >= 10) & ~pl.col("deg"))
    print("лент n >= 10 с невырожденным D:", t.height, flush=True)
    rows = []
    for h in halves:
        for var in ("full", "nolab"):
            pc = f"pval_{h}_{var}"
            post, pi, pb, lr = posterior(t, pc)
            t = t.with_columns(pl.Series(f"post_{h}_{var}", post))
            order = np.argsort(-post)
            order_p = np.argsort(-t[pc].to_numpy())
            line = {"half": h, "var": var, "expected_random": float(post.sum()), "pi_top_bin": float(pi[-1]), "pi_top3": [round(float(x), 3) for x in pi[-3:]],
                    "share_post>0.5": float((post > 0.5).mean()), "n_post>0.9": int((post > 0.9).sum()), "n_post>0.5": int((post > 0.5).sum())}
            for K in (10000, 30000, 100000, 150000):
                line[f"purity_post_top{K}"] = round(float(post[order[:K]].mean()), 3)
                line[f"purity_pval_top{K}"] = round(float(post[order_p[:K]].mean()), 3)
                line[f"D_post_top{K}"] = round(float(t["D"].to_numpy()[order[:K]].mean()), 3)
            rows.append(line)
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in line.items()}, flush=True)
            print("   pi по клеткам P(val):", np.round(pi, 3).tolist(), flush=True)
    # согласованность отборов
    for a, b in (("post_A_full", "post_B_full"), ("post_A_full", "post_A_nolab"), ("post_B_full", "post_B_nolab")):
        for K in (30000, 100000):
            sa = set(t.sort(a, descending=True).head(K)["feed_id"].to_list())
            sb = set(t.sort(b, descending=True).head(K)["feed_id"].to_list())
            print(f"пересечение верхних {K} {a} и {b}: {len(sa & sb) / K:.3f}", flush=True)
    res.join(t.select("feed_id", *[c for c in t.columns if c.startswith("post_")]), on="feed_id", how="left").write_parquet(OUT / "select.parquet")
    pl.DataFrame(rows).with_columns(pl.col("pi_top3").cast(pl.List(pl.Float64))).write_json(OUT / "select_summary.json")
    va.select("feed_id", "day").write_parquet(OUT / "val_day.parquet")


if __name__ == "__main__":
    main()
