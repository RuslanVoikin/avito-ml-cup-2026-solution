#! /usr/bin/env python3
"""Позиции показа кандидатов train (колонка pos сырых данных) в порядке строк кэша стенда: <кэш>/pos.npy, int16 [строк кэша].

Нужны вспомогательной голове trank (цель — порядок прода). Сырые parquet читаются по одному файлу, строки сопоставляются по
(feed_id, item_id); −1 — строка не найдена. В конце — сверка на случайных лентах прямым чтением сырого файла.

    python -I trank/build_pos.py BM_train [b1_full_train]"""
import glob
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

R = Path(__file__).resolve().parents[1]
SPL = {"b1_full_train": R / "data/cache/b1_full/train", "BM_train": R / "data/cache/BM/train"}
RAW = sorted(glob.glob(str(R / "data/competition/train/impressions/*.parquet")))


def build(tag):
    t0 = time.time()
    path = SPL[tag]
    feed = np.load(path / "feed.npy")
    ml = np.load(path / "mlen.npy").astype(np.int64)
    item = np.load(path / "item.npy", mmap_mode="r")
    off = np.r_[0, np.cumsum(ml)]
    order = np.argsort(feed, kind="stable")
    fs = feed[order]
    tmp = path / "pos.tmp.npy"
    out = np.lib.format.open_memmap(tmp, "w+", np.int16, (int(off[-1]),))
    out[:] = -1
    found = dup = 0
    for k, fn in enumerate(RAW):
        d = pl.read_parquet(fn, columns=["feed_id", "item_id", "pos"])
        fid = d["feed_id"].to_numpy()
        ix = np.searchsorted(fs, fid)
        ok = (ix < len(fs)) & (fs[np.minimum(ix, len(fs) - 1)] == fid)
        if not ok.any():
            continue
        d = d.filter(pl.Series(ok)).with_columns(pl.Series("ci", order[ix[ok]].astype(np.int64)))
        e = d.explode(["item_id", "pos"], empty_as_null=True).select("ci", "item_id", "pos").unique(["ci", "item_id"], keep="first")
        ci = d["ci"].to_numpy()
        rows = np.concatenate([np.arange(off[i], off[i + 1]) for i in ci])
        c = pl.DataFrame({"ci": np.repeat(ci, ml[ci]), "item_id": np.asarray(item[rows]), "row": rows})
        dup += c.height - c.unique(["ci", "item_id"]).height
        j = c.join(e, on=["ci", "item_id"], how="left")
        p = j["pos"].fill_null(-1).to_numpy().astype(np.int16)
        out[j["row"].to_numpy()] = p
        found += int((p >= 0).sum())
        if k % 64 == 0:
            print(f"[{time.time() - t0:5.0f}s] {tag} файл {k}/{len(RAW)} найдено строк {found:,}", flush=True)
    out.flush()
    miss = int((np.asarray(out) < 0).sum()) if off[-1] < 80_000_000 else int(sum((np.asarray(out[s:s + 20_000_000]) < 0).sum() for s in range(0, int(off[-1]), 20_000_000)))
    del out
    tmp.replace(path / "pos.npy")
    print(f"{tag}: строк {off[-1]:,}, найдено {found:,}, без позиции {miss:,}, повторов (лента, объявление) в кэше {dup:,}; {time.time() - t0:.0f} с", flush=True)
    check(tag)


def check(tag, n=300):
    """Сверка: для случайных лент кэша позиции из сырого файла по порядку элементов."""
    path = SPL[tag]
    feed = np.load(path / "feed.npy")
    ml = np.load(path / "mlen.npy").astype(np.int64)
    off = np.r_[0, np.cumsum(ml)]
    item = np.load(path / "item.npy", mmap_mode="r")
    pos = np.load(path / "pos.npy", mmap_mode="r")
    rng = np.random.default_rng(0)
    d = pl.read_parquet(RAW[int(rng.integers(len(RAW)))], columns=["feed_id", "item_id", "pos"])
    lut = {int(f): i for i, f in enumerate(feed)} if len(feed) < 2_000_000 else None
    bad = seen = same_order = 0
    for f, it, ps in d.head(4000).iter_rows():
        i = lut.get(f) if lut is not None else (int(np.flatnonzero(feed == f)[0]) if (feed == f).any() else None)
        if i is None:
            continue
        seen += 1
        m = dict(zip(it, ps))
        ci, cp = np.asarray(item[off[i]:off[i + 1]]), np.asarray(pos[off[i]:off[i + 1]])
        bad += int(any(m.get(int(a), -1) != int(b) for a, b in zip(ci, cp)))
        same_order += int(len(it) == len(ci) and (np.asarray(it) == ci).all())
        if seen >= n:
            break
    print(f"{tag}: сверка {seen} лент — расхождений {bad}; порядок кандидатов кэша = сырому в {same_order} лентах", flush=True)
    assert bad == 0


if __name__ == "__main__":
    for t in sys.argv[1:]:
        build(t)
