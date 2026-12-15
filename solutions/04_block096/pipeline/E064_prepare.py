"""E064: кэш подмножества лент train из data/cache/b1_full/train (E046) в формате E041, плюс всегда отложенные ленты h250 == 1.

  python -I pipeline/E064_prepare.py --feeds runs/064_random_train/sets.parquet --out data/cache/E064/s2
  python -I pipeline/E064_prepare.py --feeds runs/064_random_train/step3_all.parquet --base-mod 5 --out data/cache/E064/s3

--base-mod M добавляет ленты h250 % M == 0 (база 20% train, как в E041). Порядок лент как в b1_full, таблица эмбеддингов своя.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "cache" / "b1_full" / "train"


def seg_index(off, lens, ids):
    """Индексы строк для лент ids по смещениям off и длинам lens (векторно)."""
    L = lens[ids]
    start = np.repeat(off[ids] - np.r_[0, np.cumsum(L)[:-1]], L)
    return start + np.arange(L.sum())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--feeds", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--base-mod", type=int, default=0)
    a = p.parse_args()
    t0 = time.time()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    L = lambda k: np.load(SRC / f"{k}.npy", mmap_mode="r")  # noqa: E731
    feed, h250 = np.asarray(L("feed")), np.asarray(L("h250"))
    want = pl.read_parquet(ROOT / a.feeds)["feed_id"].unique().to_numpy()
    keep = np.isin(feed, want) | (h250 == 1)
    if a.base_mod:
        keep |= h250 % a.base_mod == 0
    ids = np.flatnonzero(keep)
    print("лент", len(ids), "из списка найдено", int(np.isin(want, feed[ids]).sum()), "из", len(want), flush=True)
    mlen, hlen = np.asarray(L("mlen")).astype(np.int64), np.asarray(L("hlen")).astype(np.int64)
    coff, hoff = np.r_[0, np.cumsum(mlen)[:-1]], np.r_[0, np.cumsum(hlen)[:-1]]
    ci, hi = seg_index(coff, mlen, ids), seg_index(hoff, hlen, ids)
    for k in ("feed", "h250", "mlen", "hlen"):
        np.save(out / f"{k}.npy", np.asarray(L(k))[ids])
    for k in ("item", "target", "f", "cat"):
        np.save(out / f"{k}.npy", np.asarray(L(k)[ci]))
    for k in ("hev", "hcat", "hsrc"):
        np.save(out / f"{k}.npy", np.asarray(L(k)[hi]))
    np.save(out / "user.npy", np.asarray(L("user")[ids]))
    cidx, hidx = np.asarray(L("cidx")[ci]), np.asarray(L("hidx")[hi])
    used = np.unique(np.r_[cidx[cidx >= 0], hidx[hidx >= 0]])
    for k, v in (("cidx", cidx), ("hidx", hidx)):
        m = v >= 0
        v[m] = np.searchsorted(used, v[m])
        np.save(out / f"{k}.npy", v)
    E = L("emb")
    emb = np.empty((len(used), E.shape[1]), np.int8)
    for i in range(0, len(used), 2_000_000):
        emb[i:i + 2_000_000] = E[used[i:i + 2_000_000]]
    np.save(out / "emb.npy", emb)
    print("кандидатов", len(ci), "событий", len(hi), "эмбеддингов", len(used), "сек", round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
