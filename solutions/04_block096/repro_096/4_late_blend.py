#! /usr/bin/env python3
"""Этап 4 (вне run_all.sh): финальный файл команды `blend_B2_late28_m10` из смеси команды B2, файла решения 1 без блока 096 (WR) и блока 096.

Public — первые 30 % лент test по времени (26.09 и утро 27.09), private — остальные. Ленты до 28.09 (МСК) берутся из B2
без изменений, бит в бит. На лентах 28–29.09 доля блока 096 снижается:

    S = z(B2) + DELTA·(z(096) − z(WR)),   DELTA = −0.1

z — стандартизация оценки внутри ленты. B2 ≈ 0.642·z(WR) + 0.368·z(096), поэтому на 28–29.09 доля блока падает примерно
с 0.37 до 0.27. Меток не нужно. Порядок и типы строк — как у B2.

    python -I repro_096/4_late_blend.py B2=<смесь команды> WR=<файл решения 1 без блока 096> OUT=<итог> \
        [BLOCK=runs/block_096/block_096_test.parquet] [REF=<отправленный файл>] [DELTA=-0.1] [LATE=28] [FEEDS=<время лент>]

  B2     cand_m096v_B2_wr58_w40.parquet — исходная смесь команды; есть в архиве (team_inputs/). Блендинг команды
         (blend/) строит близкую версию _twin
  WR     cand_r4_mix_hzpol26_top_p15_t10_wr58.parquet — та же смесь без блока 096; есть в архиве (team_inputs/)
  BLOCK  блок 096 на test (этап 3); отправленный файл собран с исходным submission_096.parquet
  REF    отправленный blend_B2_late28_m10.parquet — сверка ключей и значений
Время лент — FEEDS, по умолчанию data/cache/portal/feeds_test.parquet (этап 0, часть base). С исходными B2, WR и блоком результат совпадает
с отправленным файлом бит в бит; с блоком из повторного прогона отличается только на лентах 28–29.09.
"""
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
D6 = 20702  # номер дня 06.09.2026 от начала эпохи (МСК)


def arg(key, default=None):
    return next((a[len(key) + 1:] for a in sys.argv[1:] if a.startswith(key + "=")), default)


def main():
    b2p, wrp, outp = arg("B2"), arg("WR"), arg("OUT")
    if not (b2p and wrp and outp):
        sys.exit(__doc__)
    blk = arg("BLOCK", str(ROOT / "runs/block_096/block_096_test.parquet"))
    ref, delta, late_day = arg("REF"), float(arg("DELTA", "-0.1")), int(arg("LATE", "28"))

    b2 = pl.read_parquet(b2p).with_row_index("i")
    n0 = len(b2)
    assert b2.select("feed_id", "item_id").is_duplicated().sum() == 0, "повторы ключей в B2"
    d = b2.rename({"score": "b"})
    for nm, p in (("r", wrp), ("o", blk)):
        x = pl.read_parquet(p).unique(["feed_id", "item_id"]).select(
            pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32), pl.col("score").alias(nm))
        d = d.join(x, on=["feed_id", "item_id"], how="left")
    fd = pl.read_parquet(arg("FEEDS", str(ROOT / "data/cache/portal/feeds_test.parquet")), columns=["feed_id", "ts"]).with_columns(
        ((pl.col("ts").cast(pl.Int64) + 10800) // 86400 - D6 + 6).alias("day"))
    d = d.join(fd.select("feed_id", "day", "ts"), on="feed_id", how="left")
    assert len(d) == n0 and d["r"].null_count() == 0 and d["o"].null_count() == 0 and d["day"].null_count() == 0, "ключи файлов не совпали"
    d = d.sort(["feed_id", "i"])
    f = d["feed_id"].to_numpy()
    st = np.flatnonzero(np.r_[True, f[1:] != f[:-1]])
    cnt = np.diff(np.r_[st, len(f)])
    g = np.repeat(np.arange(len(st)), cnt)

    def z(x):
        m = np.add.reduceat(x, st) / cnt
        sd = np.sqrt(np.maximum(np.add.reduceat(x * x, st) / cnt - m * m, 0))
        return np.where(sd[g] > 1e-9, (x - m[g]) / np.maximum(sd[g], 1e-9), 0.0)

    zb, zr, zo = (z(d[c].to_numpy().astype(np.float64)) for c in ("b", "r", "o"))
    day = d["day"].to_numpy()
    fday = day[st]
    late = day >= late_day
    print(f"лент {len(st):,}, строк {n0:,};  по дням: " + ", ".join(f"{k}.09 — {int((fday == k).sum()):,}" for k in np.unique(fday)))
    c = np.linalg.lstsq(np.c_[zr, zo], zb, rcond=None)[0]
    print(f"B2 ≈ {c[0]:.3f}·z(WR) + {c[1]:.3f}·z(096);  меняются ленты с {late_day}.09: {np.mean(fday >= late_day):.3f} лент, {late.mean():.3f} строк")

    back = np.argsort(d["i"].to_numpy(), kind="stable")
    s = np.where(late, zb + delta * (zo - zr), d["b"].to_numpy().astype(np.float64)).astype(np.float32)
    out = b2.select("feed_id", "item_id").with_columns(pl.Series("score", s[back]))
    assert len(out) == n0 and out["score"].is_finite().all() and out.schema == b2.drop("i").schema
    same = out["score"].to_numpy() == b2["score"].to_numpy()
    assert same[~late[back]].all(), "ранние ленты должны совпадать с B2 бит в бит"
    Path(outp).parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(outp)
    cc = np.corrcoef(zb[late], (zb + delta * (zo - zr))[late])[0, 1]
    print(f"{outp}: DELTA = {delta:+.2f};  строк без изменений {same.mean():.3f};  на изменённых лентах корр. с B2 {cc:.5f}")
    if ref:
        r = pl.read_parquet(ref)
        keys = len(r) == n0 and bool((r["feed_id"] == out["feed_id"]).all() and (r["item_id"] == out["item_id"]).all())
        if keys:
            a, b = r["score"].to_numpy(), out["score"].to_numpy()
            print(f"сверка с {Path(ref).name}: ключи совпали, равных значений {np.mean(a == b):.6f}, макс. |разность| {np.abs(a - b).max():.2e}")
        else:
            print(f"сверка с {Path(ref).name}: ключи НЕ совпали")


if __name__ == "__main__":
    main()
