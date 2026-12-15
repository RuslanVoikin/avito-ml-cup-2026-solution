"""E041 (В1): дополняет кэш E036 (data/cache/b1) полями f1-f5, category_id, history__category_id, history__event_source.

  python -I pipeline/E041_prepare.py          # train и val: порядок строк как в E036, сверка по feed/mlen/hlen
  python -I pipeline/E041_prepare.py --test   # test целиком: те же поля плюс кэш эмбеддингов, target нулевой
"""
import argparse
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
FS = ["f1", "f2", "f3", "f4", "f5"]
EX = dict(empty_as_null=True)


def read_more(path, split):
    h = pl.col("feed_id").hash(seed=42)
    cols = ["feed_id", "item_id", "category_id", *FS, "history__category_id", "history__event_source"]
    if split == "test":
        cols += ["item_id__embedding_idx", "user_embedding", "history__item_id__embedding_idx", "history__event_type"]
    lf = pl.scan_parquet(path).select(*cols, (h % 250).cast(pl.Int16).alias("h250"))
    if split == "train":
        lf = lf.filter((pl.col("h250") % 5 == 0) | (pl.col("h250") == 1))
    df = lf.collect()
    hl = df["history__category_id"].list.len()
    dh = df.filter(hl > 0)
    F = np.stack([df[k].explode(**EX).fill_null(float("nan")).fill_nan(0.5).to_numpy().astype(np.float32) for k in FS], axis=1)
    out = {
        "feed": df["feed_id"].to_numpy(),
        "mlen": df["item_id"].list.len().to_numpy().astype(np.int32),
        "hlen": hl.to_numpy().astype(np.int32),
        "f": F,
        "cat": df["category_id"].explode(**EX).fill_null(0).to_numpy().astype(np.int8),
        "hcat": dh["history__category_id"].explode(**EX).fill_null(0).to_numpy().astype(np.int8),
        "hsrc": dh["history__event_source"].explode(**EX).fill_null(0).to_numpy().astype(np.int8),
    }
    if split == "test":
        out["h250"] = df["h250"].to_numpy()
        out["item"] = df["item_id"].explode(**EX).to_numpy()
        out["cidx"] = df["item_id__embedding_idx"].explode(**EX).fill_null(-1).to_numpy().astype(np.int32)
        out["hidx"] = dh["history__item_id__embedding_idx"].explode(**EX).fill_null(-1).to_numpy().astype(np.int32)
        out["hev"] = dh["history__event_type"].explode(**EX).fill_null(0).to_numpy().astype(np.int8)
        out["user"] = df["user_embedding"].explode(**EX).to_numpy().astype(np.int8).reshape(-1, 128)
    return out


def main():
    from joblib import Parallel, delayed

    from src.common import DATA, item_embeddings

    p = argparse.ArgumentParser()
    p.add_argument("--test", action="store_true")
    args = p.parse_args()
    for split in ["test"] if args.test else ["val", "train"]:
        t0 = time.time()
        d0 = CACHE / split
        d0.mkdir(exist_ok=True, parents=True)
        paths = sorted(str(x) for x in (DATA / split / "impressions").glob("*.parquet"))
        parts = Parallel(n_jobs=5, backend="loky", batch_size=1)(delayed(read_more)(x, split) for x in paths)
        d = {k: np.concatenate([x[k] for x in parts]) for k in parts[0]}
        del parts
        if split == "test":
            used = np.unique(np.concatenate([d["cidx"][d["cidx"] >= 0], d["hidx"][d["hidx"] >= 0]]))
            np.save(d0 / "emb.npy", np.asarray(item_embeddings(split)[used]).astype(np.int8))
            for k in ("cidx", "hidx"):
                m = d[k] >= 0
                d[k][m] = np.searchsorted(used, d[k][m])
            d["target"] = np.zeros(len(d["cidx"]), np.int8)
            for k, v in d.items():
                np.save(d0 / f"{k}.npy", v)
        else:
            for k in ("feed", "mlen", "hlen"):
                assert np.array_equal(np.load(d0 / f"{k}.npy"), d[k]), f"порядок {k} расходится с кэшем E036"
            assert d["hcat"].shape[0] == d["hlen"].sum() and d["f"].shape[0] == d["mlen"].sum()
            for k in ("f", "cat", "hcat", "hsrc"):
                np.save(d0 / f"{k}.npy", d[k])
        print(split, "лент", len(d["feed"]), "кандидатов", len(d["f"]), "событий", int(d["hlen"].sum()), "сек", round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
