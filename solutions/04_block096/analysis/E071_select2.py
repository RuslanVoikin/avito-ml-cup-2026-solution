"""E071: апостериорная вероятность случайного порядка для лент, которые E064 не оценивал: короткие (n < 10) и с вырожденной D (какой-то из f1, f3, f4, f5 постоянен).

  python -I analysis/E071_select2.py

D_k = (сумма знаковых rho по непостоянным f) · sqrt(n − 1) / sqrt(k), k — число непостоянных f (при k = 4 совпадает с D из E063). D0_k — то же после перестановки.
Апостериорная — функция posterior() из E064_select.py, отдельно для каждой группы: своя EM по 20 клеткам P(val) внутри группы,
f0 по D0_k и f1 по D_k лент группы с P(val) < 0.1 той же клетки длины. У основной группы (n >= 10, k = 4) остаётся post из E064.
Лент с k = 0 две, у них post = 0.
Выход: runs/064_random_train/select2.parquet (feed_id, n, k, group, post2_A, post2_B).
"""
import importlib.util
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "064_random_train"
spec = importlib.util.spec_from_file_location("sel", ROOT / "pipeline" / "E064_select.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)


def main():
    ok = lambda i: ~(pl.col(f"rho_f{i}").is_nan() | pl.col(f"rho_f{i}").is_null())  # noqa: E731
    sign = {1: -1, 3: -1, 4: 1, 5: -1}
    k = sum(ok(i).cast(pl.Int32) for i in sign)
    sk = lambda suf: sum(pl.when(ok(i)).then(sign[i] * pl.col(f"rho_f{i}{suf}")).otherwise(0.0).fill_nan(0.0) for i in sign)  # noqa: E731
    st = pl.read_parquet(ROOT / "runs/063_random_feeds/feeds.parquet").with_columns(k.alias("k"))
    st = st.with_columns((sk("") * (pl.col("n") - 1).sqrt() / pl.col("k").clip(1).sqrt()).alias("D"),
                         (sk("_null") * (pl.col("n") - 1).sqrt() / pl.col("k").clip(1).sqrt()).alias("D0")).select("feed_id", "n", "k", "D", "D0")
    sel = pl.read_parquet(OUT / "select.parquet").select("feed_id", "pval_A_nolab", "pval_B_nolab", "post_A_nolab", "post_B_nolab")
    t = st.join(sel, on="feed_id", how="left")
    t = t.with_columns(pl.when((pl.col("n") >= 10) & (pl.col("k") == 4)).then(pl.lit("main"))
                       .when(pl.col("k") == 0).then(pl.lit("none"))
                       .when(pl.col("n") < 10).then(pl.lit("short")).otherwise(pl.lit("degen")).alias("group"))
    print(t.group_by("group").len().sort("group"), flush=True)
    parts = [t.filter(pl.col("group") == "main").with_columns(pl.col("post_A_nolab").alias("post2_A"), pl.col("post_B_nolab").alias("post2_B")),
             t.filter(pl.col("group") == "none").with_columns(pl.lit(0.0).alias("post2_A"), pl.lit(0.0).alias("post2_B"))]
    for g in ("short", "degen"):
        x = t.filter(pl.col("group") == g)
        for h in "AB":
            post, pi, pb, lr = S.posterior(x, f"pval_{h}_nolab")
            x = x.with_columns(pl.Series(f"post2_{h}", post))
            print(f"[{g} {h}] лент {x.height}: ожидаемо случайных {post.sum():,.0f}, pi верхних клеток {np.round(pi[-4:], 3).tolist()}, "
                  f"post > 0.5: {(post > 0.5).sum()}, > 0.1: {(post > 0.1).sum()}; D среднее {x['D'].mean():+.3f}, D0 {x['D0'].mean():+.3f}", flush=True)
        parts.append(x)
    res = pl.concat([p.select("feed_id", "n", "k", "group", pl.col("post2_A").cast(pl.Float64), pl.col("post2_B").cast(pl.Float64)) for p in parts])
    assert res.height == st.height and res["feed_id"].is_unique().all()
    res.write_parquet(OUT / "select2.parquet")
    print(res.group_by("group").agg(pl.col("post2_A").sum().round(0), (pl.col("post2_A") > 0.1).sum().alias("n_post>0.1"), (pl.col("post2_A") > 0.5).sum().alias("n_post>0.5")).sort("group"))


if __name__ == "__main__":
    main()
