"""Item-item co-visitation from past histories (invisible to the NN, which has no item ids): for each val / test candidate,
how often it co-occurs (within ±5 events of one history) with the user's last 20 history items in OTHER users' earlier
histories (train for val; train + val for test).

    python -I scripts/build_covis.py --reference data/compact/train_000_063 ... --features-dir data/features_covis

With train16 as the source: 0.11% of val candidates are covered, contact rate 5.31% vs 1.58%.
Output: <features-dir>/<target>_covis.parquet, row-aligned with the target's candidates: covis (log1p of the summed
co-occurrence counts with the anchors).
"""

from pathlib import Path

import click
import numpy as np
import polars as pl

from avito.io import Split

WINDOW, LAST = 5, 20


def anchors_of(split: Split) -> pl.DataFrame:
    hoff = np.asarray(split.hist_off); item = np.asarray(split.hist_item).astype(np.int64)
    ends = np.minimum(hoff[1:], hoff[:-1] + LAST)
    feed = np.concatenate([np.full(e - s, f) for f, (s, e) in enumerate(zip(hoff[:-1], ends))])
    rows = np.concatenate([np.arange(s, e) for s, e in zip(hoff[:-1], ends)])
    return pl.DataFrame({"f": feed, "a": item[rows]}).unique()


def pair_counts(split: Split, anchors: np.ndarray, cands: np.ndarray) -> pl.DataFrame:
    hoff = np.asarray(split.hist_off); item = np.asarray(split.hist_item).astype(np.int64)
    feed = np.repeat(np.arange(len(hoff) - 1), np.diff(hoff))
    is_a, is_c = np.isin(item, anchors), np.isin(item, cands)
    out = []
    for d in range(1, WINDOW + 1):
        for sign in (1, -1):
            i = np.flatnonzero(is_a)
            j = i + sign * d
            ok = (j >= 0) & (j < len(item))
            i, j = i[ok], j[ok]
            m = (feed[i] == feed[j]) & is_c[j] & (item[i] != item[j])
            out.append(pl.DataFrame({"a": item[i[m]], "c": item[j[m]]}))
    return pl.concat(out).group_by(["a", "c"]).agg(pl.len().alias("n"))


@click.command()
@click.option("--reference", "reference_paths", multiple=True, required=True, type=click.Path(path_type=Path, exists=True))
@click.option("--val", "val_path", default="data/compact/val", show_default=True, type=click.Path(path_type=Path))
@click.option("--test", "test_path", default="data/compact/test", show_default=True, type=click.Path(path_type=Path))
@click.option("--features-dir", required=True, type=click.Path(path_type=Path))
def main(reference_paths, val_path: Path, test_path: Path, features_dir: Path):
    features_dir.mkdir(parents=True, exist_ok=True)
    val, test = Split(val_path), Split(test_path)
    targets = {"val": (val, anchors_of(val)), "test": (test, anchors_of(test))}
    anchors = np.unique(np.concatenate([a["a"].to_numpy() for _, a in targets.values()]))
    cands = np.unique(np.concatenate([np.asarray(s.cand_item).astype(np.int64) for s, _ in targets.values()]))
    total = None
    for path in reference_paths:
        p = pair_counts(Split(path), anchors, cands)
        total = p if total is None else pl.concat([total, p]).group_by(["a", "c"]).agg(pl.col("n").sum())
        print(f"{path}: pairs {total.height}", flush=True)
    for name, (split, anchor_frame) in targets.items():
        source = total
        if name == "test":  # val histories are past for test
            source = pl.concat([total, pair_counts(val, anchors, cands)]).group_by(["a", "c"]).agg(pl.col("n").sum())
        off = np.asarray(split.cand_off)
        cand = pl.DataFrame({"row": np.arange(int(off[-1])), "f": np.repeat(np.arange(len(off) - 1), np.diff(off)),
                             "c": np.asarray(split.cand_item).astype(np.int64)})
        score = anchor_frame.join(source, on="a", how="inner").group_by(["f", "c"]).agg(pl.col("n").sum().alias("s"))
        s = cand.join(score, on=["f", "c"], how="left").sort("row")["s"].fill_null(0).to_numpy()
        target = features_dir / f"{split.path.name}_covis.parquet"
        pl.DataFrame({"covis": np.log1p(s).astype(np.float32)}).write_parquet(target)
        print(f"{target}: covered {(s > 0).mean() * 100:.2f}%", flush=True)


if __name__ == "__main__":
    main()
