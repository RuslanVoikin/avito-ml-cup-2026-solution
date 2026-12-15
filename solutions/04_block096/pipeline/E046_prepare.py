"""E046: кэш всего train, все поля E036 и E041, столбец h250 тот же (отложенные ленты h250 == 1 исключает обучение). Пишет в data/cache/b1_full/train.
Отличия от E043_prepare.py: нет фильтра, массивы сохраняются и освобождаются по одному, эмбеддинги пишутся кусками: так меньше пик памяти.

  python -I pipeline/E046_prepare.py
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

OUT = ROOT / "data" / "cache" / "b1_full" / "train"
FS = ["f1", "f2", "f3", "f4", "f5"]
EX = dict(empty_as_null=True)
DIM = 128


def read_part(path):
    h = pl.col("feed_id").hash(seed=42)
    cols = ["feed_id", "item_id", "target", "category_id", *FS, "item_id__embedding_idx", "user_embedding",
            "history__item_id__embedding_idx", "history__event_type", "history__category_id", "history__event_source"]
    df = pl.scan_parquet(path).select(*cols, (h % 250).cast(pl.Int16).alias("h250")).collect()
    hl = df["history__item_id__embedding_idx"].list.len()
    dh = df.filter(hl > 0)
    out = {
        "feed": df["feed_id"].to_numpy(),
        "h250": df["h250"].to_numpy(),
        "mlen": df["item_id"].list.len().to_numpy().astype(np.int32),
        "hlen": hl.to_numpy().astype(np.int32),
        "item": df["item_id"].explode(**EX).to_numpy(),
        "target": df["target"].explode(**EX).to_numpy().astype(np.int8),
        "cidx": df["item_id__embedding_idx"].explode(**EX).fill_null(-1).to_numpy().astype(np.int32),
        "hidx": dh["history__item_id__embedding_idx"].explode(**EX).fill_null(-1).to_numpy().astype(np.int32),
        "hev": dh["history__event_type"].explode(**EX).fill_null(0).to_numpy().astype(np.int8),
        "user": df["user_embedding"].explode(**EX).to_numpy().astype(np.int8).reshape(-1, DIM),
        "f": np.stack([df[k].explode(**EX).fill_null(float("nan")).fill_nan(0.5).to_numpy().astype(np.float32) for k in FS], axis=1),
        "cat": df["category_id"].explode(**EX).fill_null(0).to_numpy().astype(np.int8),
        "hcat": dh["history__category_id"].explode(**EX).fill_null(0).to_numpy().astype(np.int8),
        "hsrc": dh["history__event_source"].explode(**EX).fill_null(0).to_numpy().astype(np.int8),
    }
    assert out["hidx"].shape[0] == out["hlen"].sum() == out["hcat"].shape[0] and out["cidx"].shape[0] == out["mlen"].sum() == out["f"].shape[0]
    return out


def main():
    from joblib import Parallel, delayed

    from src.common import DATA, item_embeddings

    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    paths = sorted(str(x) for x in (DATA / "train" / "impressions").glob("*.parquet"))
    parts = Parallel(n_jobs=5, backend="loky", batch_size=1)(delayed(read_part)(x) for x in paths)
    keys = list(parts[0])
    n_c = n_h = 0
    for k in keys:  # idx-столбцы последними: для них нужна таблица used
        if k in ("cidx", "hidx"):
            continue
        v = np.concatenate([x.pop(k) for x in parts])
        n_c, n_h = (len(v) if k == "item" else n_c), (len(v) if k == "hev" else n_h)
        np.save(OUT / f"{k}.npy", v)
        del v
    cidx, hidx = np.concatenate([x.pop("cidx") for x in parts]), np.concatenate([x.pop("hidx") for x in parts])
    del parts
    assert len(cidx) == n_c and len(hidx) == n_h
    print("кандидатов", n_c, "событий", n_h, "сек", round(time.time() - t0), flush=True)
    used = np.unique(np.concatenate([cidx[cidx >= 0], hidx[hidx >= 0]]))
    for k, v in (("cidx", cidx), ("hidx", hidx)):
        m = v >= 0
        v[m] = np.searchsorted(used, v[m])
        np.save(OUT / f"{k}.npy", v)
    del cidx, hidx
    E = item_embeddings("train")
    out = np.lib.format.open_memmap(OUT / "emb.npy", mode="w+", dtype=np.int8, shape=(len(used), DIM))
    for i in range(0, len(used), 2_000_000):
        out[i:i + 2_000_000] = E[used[i:i + 2_000_000]].astype(np.int8)
    out.flush()
    print("строк эмбеддингов", len(used), "всего сек", round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
