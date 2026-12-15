"""E063. Есть ли в train ленты со случайным порядком показа (как в val/test).

  python -I pipeline/E063_random_feeds.py

Для каждой ленты train считаем статистики связи порядка показа `pos` с тем, что мог учитывать прод:
  rho_k — корреляция Спирмена pos и f_k (средние ранги при ничьих), k = 1..5;
  adj   — доля соседних по pos пар с одной категорией минус её ожидание при случайном порядке;
  tpos  — средний нормированный ранг позитивов по pos (0 — верх).
Те же статистики считаем после одной случайной перестановки pos внутри ленты: это нулевое распределение
той же ленты. Случайные ленты в train выглядели бы как лишняя масса у нуля относительно этой смеси.
Выход: runs/063_random_feeds/feeds.parquet — по строке на ленту.
"""
import glob
import os
import time
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "1")
import numba as nb  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "competition" / "train" / "impressions"
OUT = ROOT / "runs" / "063_random_feeds"
OUT.mkdir(parents=True, exist_ok=True)
F = ["f1", "f2", "f3", "f4", "f5"]


@nb.njit
def avg_rank(x):
    n = len(x)
    o = np.argsort(x, kind="mergesort")
    r = np.empty(n, np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and x[o[j + 1]] == x[o[i]]:
            j += 1
        v = 0.5 * (i + j)
        for k in range(i, j + 1):
            r[o[k]] = v
        i = j + 1
    return r


@nb.njit
def corr(a, b):
    ma, mb = a.mean(), b.mean()
    sa, sb = 0.0, 0.0
    c = 0.0
    for i in range(len(a)):
        c += (a[i] - ma) * (b[i] - mb)
        sa += (a[i] - ma) ** 2
        sb += (b[i] - mb) ** 2
    if sa <= 0 or sb <= 0:
        return np.nan
    return c / np.sqrt(sa * sb)


@nb.njit
def stats_one(p, f, cat, tgt):
    """p — позиции (перестановка или настоящие), f — (5, n), cat, tgt."""
    n = len(p)
    rp = avg_rank(p.astype(np.float64))
    out = np.full(7, np.nan)
    for k in range(5):
        out[k] = corr(rp, avg_rank(f[k]))
    o = np.argsort(p)
    same = 0
    for i in range(n - 1):
        if cat[o[i]] == cat[o[i + 1]]:
            same += 1
    # ожидание доли совпадений соседей при случайном порядке: sum c(c-1) / (n(n-1))
    cs = np.sort(cat)
    e = 0.0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and cs[j + 1] == cs[i]:
            j += 1
        c = j - i + 1
        e += c * (c - 1)
        i = j + 1
    out[5] = same / (n - 1) - e / (n * (n - 1))
    npos = 0
    s = 0.0
    for i in range(n):
        if tgt[i] > 0:
            npos += 1
            s += rp[i] / (n - 1)
    if npos > 0:
        out[6] = s / npos
    return out


@nb.njit
def run(off, pos, f, cat, tgt, seed):
    nf = len(off) - 1
    real = np.full((nf, 7), np.nan)
    null = np.full((nf, 7), np.nan)
    np.random.seed(seed)
    for i in range(nf):
        a, b = off[i], off[i + 1]
        if b - a < 3:
            continue
        p = pos[a:b]
        real[i] = stats_one(p, f[:, a:b], cat[a:b], tgt[a:b])
        null[i] = stats_one(np.random.permutation(p), f[:, a:b], cat[a:b], tgt[a:b])
    return real, null


def one(path, seed):
    d = pl.read_parquet(path, columns=["feed_id", "timestamp", "user_id", "category_id", "pos", "target", *F])
    n = d["pos"].list.len().to_numpy().astype(np.int64)
    off = np.r_[0, np.cumsum(n)].astype(np.int64)
    pos = d["pos"].explode(empty_as_null=True).to_numpy().astype(np.int64)
    cat = d["category_id"].explode(empty_as_null=True).to_numpy().astype(np.int64)
    tgt = d["target"].explode(empty_as_null=True).to_numpy().astype(np.int64)
    f = np.stack([np.nan_to_num(d[c].explode(empty_as_null=True).to_numpy().astype(np.float64), nan=-9.0) for c in F])
    assert len(pos) == off[-1] == len(cat) == f.shape[1]
    real, null = run(off, pos, f, cat, tgt, seed)
    names = [f"rho_f{k}" for k in range(1, 6)] + ["adj", "tpos"]
    cols = {"feed_id": d["feed_id"], "timestamp": d["timestamp"], "user_id": d["user_id"], "n": n,
            "pos_max": d["pos"].list.max().cast(pl.Int64), "npos": d["target"].list.sum().cast(pl.Int64)}
    for j, nm in enumerate(names):
        cols[nm] = real[:, j]
        cols[nm + "_null"] = null[:, j]
    return pl.DataFrame(cols)


def main():
    t0 = time.time()
    files = sorted(glob.glob(str(RAW / "part-*.parquet")))
    parts = Parallel(n_jobs=8)(delayed(one)(f, i) for i, f in enumerate(files))
    df = pl.concat(parts)
    df.write_parquet(OUT / "feeds.parquet")
    print("лент", df.height, f"{time.time() - t0:.0f}c")


if __name__ == "__main__":
    main()
