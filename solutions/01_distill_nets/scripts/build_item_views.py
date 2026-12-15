"""Past popularity of each val / test candidate among OTHER users: history events with the same item in the reference
splits (all earlier than the target: train for val; train + val for test), by event type.

    python -I scripts/build_item_views.py --reference data/compact/train16 --features-dir data/features_views16

On val with train16 as the reference (19% coverage) 0.06 · z(log1p(type-1 count)) on top of blend-09 gives +0.0011 on
both val halves, and it adds up with the listing-change term (corr 0.13; together +0.0018).

Output: <features-dir>/<target>_views.parquet, row-aligned with the target's candidates: views_t1 (log1p of type-1
events), views_all (log1p of all events).
"""

from pathlib import Path

import click
import numpy as np
import polars as pl

from avito.io import Split


def counts(split: Split) -> pl.DataFrame:
    return (pl.DataFrame({"item": np.asarray(split.hist_item).astype(np.int64), "et": np.asarray(split.hist_etype).astype(np.int64)})
            .group_by("item").agg((pl.col("et") == 1).sum().alias("t1"), pl.len().alias("all")))


@click.command()
@click.option("--reference", "reference_paths", multiple=True, required=True, type=click.Path(path_type=Path, exists=True),
              help="train chunks (earlier than val and test)")
@click.option("--val", "val_path", default="data/compact/val", show_default=True, type=click.Path(path_type=Path))
@click.option("--test", "test_path", default="data/compact/test", show_default=True, type=click.Path(path_type=Path))
@click.option("--features-dir", required=True, type=click.Path(path_type=Path))
def main(reference_paths, val_path: Path, test_path: Path, features_dir: Path):
    features_dir.mkdir(parents=True, exist_ok=True)
    total = None
    for path in reference_paths:
        c = counts(Split(path))
        total = c if total is None else pl.concat([total, c]).group_by("item").agg(pl.col("t1").sum(), pl.col("all").sum())
        print(f"{path}: items with past events {total.height}", flush=True)
    val, test = Split(val_path), Split(test_path)
    for name, split, extra in (("val", val, None), ("test", test, val)):
        ref = total if extra is None else pl.concat([total, counts(extra)]).group_by("item").agg(pl.col("t1").sum(), pl.col("all").sum())
        rows = pl.DataFrame({"row": np.arange(int(np.asarray(split.cand_off)[-1])), "item": np.asarray(split.cand_item).astype(np.int64)})
        j = rows.join(ref, on="item", how="left").sort("row").fill_null(0)
        out = pl.DataFrame({"views_t1": np.log1p(j["t1"].to_numpy()).astype(np.float32),
                            "views_all": np.log1p(j["all"].to_numpy()).astype(np.float32)})
        target = features_dir / f"{split.path.name}_views.parquet"
        out.write_parquet(target)
        print(f"{target}: coverage {(j['all'].to_numpy() > 0).mean() * 100:.1f}%", flush=True)


if __name__ == "__main__":
    main()
