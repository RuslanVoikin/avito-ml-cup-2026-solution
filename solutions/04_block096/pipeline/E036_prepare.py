"""E036: базовый кэш лент data/cache/b1 для val и 20 % train — ключи, длины, индексы эмбеддингов, история, вектор пользователя.

  python -I pipeline/E036_prepare.py     # CPU, 5 процессов
Остальные поля (f1–f5, категории, источники событий) дописывает pipeline/E041_prepare.py; кэш test он строит целиком сам.
"""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

CACHE = ROOT / "data" / "cache" / "b1"
DIM = 128


def read_part(path, split):
    h = pl.col("feed_id").hash(seed=42)
    cols = ["feed_id", "item_id", "target", "item_id__embedding_idx", "user_embedding", "history__item_id__embedding_idx", "history__event_type"]
    lf = pl.scan_parquet(path).select(*cols, (h % 250).cast(pl.Int16).alias("h250"))
    if split == "train":
        # 20 % лент (hash % 5 == 0) и отложенные ленты (hash % 250 == 1)
        lf = lf.filter((pl.col("h250") % 5 == 0) | (pl.col("h250") == 1))
    df = lf.collect()
    hl = df["history__item_id__embedding_idx"].list.len()
    dh = df.filter(hl > 0)
    out = {
        "feed": df["feed_id"].to_numpy(),
        "h250": df["h250"].to_numpy(),
        "mlen": df["item_id"].list.len().to_numpy().astype(np.int32),
        "hlen": hl.to_numpy().astype(np.int32),
        "item": df["item_id"].explode(empty_as_null=True).to_numpy(),
        "target": df["target"].explode(empty_as_null=True).to_numpy().astype(np.int8),
        "cidx": df["item_id__embedding_idx"].explode(empty_as_null=True).fill_null(-1).to_numpy().astype(np.int32),
        "hidx": dh["history__item_id__embedding_idx"].explode(empty_as_null=True).fill_null(-1).to_numpy().astype(np.int32),
        "hev": dh["history__event_type"].explode(empty_as_null=True).fill_null(0).to_numpy().astype(np.int8),
        "user": df["user_embedding"].explode(empty_as_null=True).to_numpy().astype(np.int8).reshape(-1, DIM),
    }
    assert out["hidx"].shape[0] == out["hlen"].sum() and out["cidx"].shape[0] == out["mlen"].sum()
    return out


def main():
    from joblib import Parallel, delayed

    from src.common import DATA, item_embeddings

    for split in ("val", "train"):
        t0 = time.time()
        out = CACHE / split
        out.mkdir(parents=True, exist_ok=True)
        paths = sorted(str(p) for p in (DATA / split / "impressions").glob("*.parquet"))
        parts = Parallel(n_jobs=5, backend="loky", batch_size=1)(delayed(read_part)(p, split) for p in paths)
        d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        del parts
        # компактная таблица: только встретившиеся строки эмбеддингов
        used = np.unique(np.concatenate([d["cidx"][d["cidx"] >= 0], d["hidx"][d["hidx"] >= 0]]))
        np.save(out / "emb.npy", np.asarray(item_embeddings(split)[used]).astype(np.int8))
        for k in ("cidx", "hidx"):
            m = d[k] >= 0
            d[k][m] = np.searchsorted(used, d[k][m])
        for k, v in d.items():
            np.save(out / f"{k}.npy", v)
        print(split, "лент", len(d["feed"]), "кандидатов", len(d["cidx"]), "событий", len(d["hidx"]), "строк эмбеддингов", len(used), "сек", round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
