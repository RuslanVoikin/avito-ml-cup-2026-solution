#! /usr/bin/env python3
"""Этап 3: блок 096 из готовых оценок: z(пакет 046) + 4.0·z(широкие) + 2.0·z(узкие с графом) + 0.75·z(остаточные).

z — внутри ленты; группа — среднее z своих прогонов, затем снова z. Порядок строк — как у пакета 046.
  широкие     A_lag12c_cdTpeg_w256L2_s{7,14,11,15,16,17}_e4
  узкие       A_lag12c_cdTgl_s{3,1,2}_e4
  остаточные  A_lag12c_cdRWgl_s{1,2,4,5,6,7,8,9}_e4

    python -I repro_096/3_assemble.py <каталог вывода> [PKG=<каталог пакета 046>] [REF=<прежний файл блока на test>]
Пишет <вывод>/block_096_{val,test}.parquet. С REF= сверяет test с прежним файлом: ключи и значения.
"""
import sys
from pathlib import Path

import polars as pl

R = Path(__file__).resolve().parents[1] / "runs"
GROUPS = {"t": (4.0, [f"A_lag12c_cdTpeg_w256L2_s{s}_e4" for s in (7, 14, 11, 15, 16, 17)]),
          "u": (2.0, [f"A_lag12c_cdTgl_s{s}_e4" for s in (3, 1, 2)]),
          "v": (0.75, [f"A_lag12c_cdRWgl_s{s}_e4" for s in (1, 2, 4, 5, 6, 7, 8, 9)])}
z = lambda c: ((pl.col(c) - pl.col(c).mean().over("feed_id")) / pl.col(c).std(ddof=0).over("feed_id").clip(1e-6)).fill_nan(0.0)  # noqa: E731


def block(pkg, split):
    d = pl.read_parquet(pkg / f"{split}.parquet").with_columns(pl.col("score").cast(pl.Float64).alias("p"))
    n = len(d)
    for g, (_, rs) in GROUPS.items():
        for i, r in enumerate(rs):
            b = pl.read_parquet(R / "trank" / r / f"{split}_pred.parquet").unique(["feed_id", "item_id"]).select(
                pl.col("feed_id").cast(d["feed_id"].dtype), pl.col("item_id").cast(d["item_id"].dtype), pl.col("score").cast(pl.Float64).alias(f"{g}{i}"))
            d = d.join(b, on=["feed_id", "item_id"], how="left")
            assert len(d) == n and d[f"{g}{i}"].null_count() == 0, r
    d = d.with_columns([z(c).alias(c) for c in d.columns if c[0] in "tuv" and c[1:].isdigit()])
    d = d.with_columns([pl.mean_horizontal([f"{g}{i}" for i in range(len(rs))]).alias(g) for g, (_, rs) in GROUPS.items()])
    d = d.with_columns([z(c).alias(c) for c in "ptuv"])
    s = pl.col("p") + sum(w * pl.col(g) for g, (w, _) in GROUPS.items())
    return d.select("feed_id", "item_id", s.cast(pl.Float32).alias("score"))


def main():
    out = Path(sys.argv[1])
    pkg = next((Path(a[4:]) for a in sys.argv[2:] if a.startswith("PKG=")), R / "GF4_merge/pkg/046")
    ref = next((Path(a[4:]) for a in sys.argv[2:] if a.startswith("REF=")), None)
    out.mkdir(parents=True, exist_ok=True)
    for split in ("val", "test"):
        d = block(pkg, split)
        assert d["score"].is_finite().all()
        d.write_parquet(out / f"block_096_{split}.parquet")
        msg = f"{split}: строк {len(d):,}, лент {d['feed_id'].n_unique():,} -> {out / f'block_096_{split}.parquet'}"
        if split == "test" and ref is not None:
            r = pl.read_parquet(ref)
            same = len(r) == len(d) and bool((r["feed_id"] == d["feed_id"]).all() and (r["item_id"] == d["item_id"]).all())
            diff = float((r["score"] - d["score"]).abs().max()) if same else float("nan")
            msg += f";  сверка с {ref.name}: ключи {'совпали' if same else 'НЕ совпали'}, макс. |разность| {diff:.2e}"
        print(msg)


if __name__ == "__main__":
    main()
