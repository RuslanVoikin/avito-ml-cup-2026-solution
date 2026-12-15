"""Final blend: the test predictions of the 14 models -> submission/honestfit-plus-folds5-fvrate.parquet (and, after step 2, submission/honestfit-plus-folds5.parquet).

    python blend.py [--runs runs] [--out ...fvrate.rebuilt.parquet] [--base-out ...folds5.rebuilt.parquet] [--check ...fvrate.parquet] [--check-base ...folds5.parquet]

Three steps, with the coefficients that were fitted on val (blend_weights.json, fitted by tools/scratch/honest_fit.py and tools/scratch/fv_correct.py):
  1. honest part H = sum over families f of w_f * mean over its members of z(member)      (KDP 1, AUX 1.5, DNX 1.5, AXD 3; fine-tuned members)
  2. B = z(H) + 0.5 * z(mean over the 5 fold models of z(fold model))
  3. score = B + r_24h * fv24 + r_3d * fv3d, fv = log1p of later views of the item by other users in 24 h / 3 days (cache fviews.npy),
     rescaled by the density of the feed pool in the same window (as tools/scratch/fv_correct.py with FVC_RATE=1)
z(.) is the within-feed z-score (mean 0, std 1 inside every feed). The arithmetic is the same as make_submissions.py and fv_correct.py
(float32 / float64 at the same places), so both files are bit-identical to the ones sent to the leaderboard:
B (step 2) is make_submissions.py honestfit-plus-folds5, the final score (step 3) is fv_correct.py FVC_RATE=1 on top of it.
"""
import hashlib
import json
import os
from pathlib import Path

import click
import numpy as np
import polars as pl

import train_nn

HERE = Path(__file__).resolve().parent


def z(frame: pl.DataFrame, column="score") -> pl.DataFrame:
    """Within-feed z of a (feed_id, item_id, score) frame, float64, sorted by (feed_id, item_id) - make_submissions.z."""
    frame = frame.select("feed_id", "item_id", pl.col(column).cast(pl.Float64).alias("s"))
    return frame.with_columns(((pl.col("s") - pl.col("s").mean().over("feed_id")) / (pl.col("s").std().over("feed_id") + 1e-6)).alias("z")).select("feed_id", "item_id", "z").sort("feed_id", "item_id")


def fviews_rows(folder: Path, pool: np.ndarray, ref: list[float]) -> pl.DataFrame:
    """fv_correct.cache_rows with FVC_RATE=1: the counts divided by the pool density in the same window relative to the median val window, factor <= 4."""
    offsets, feed_id = np.load(folder / "offsets.npy"), np.load(folder / "feed_id.npy")
    fv = np.asarray(np.load(folder / "fviews.npy"), dtype=np.float64)
    t = np.repeat(np.load(folder / "timestamp.npy").astype(np.int64), np.diff(offsets))
    for j, w in enumerate((86400, 3 * 86400)):
        n = np.searchsorted(pool, t + w, side="right") - np.searchsorted(pool, t, side="right")
        fv[:, j] = np.log1p(np.expm1(fv[:, j]) * np.minimum(ref[j] / np.maximum(n, 1), 4.0))
    return pl.DataFrame({"feed_id": np.repeat(feed_id, np.diff(offsets)), "item_id": np.load(folder / "item_id.npy").astype(np.int32),
                         "fv24": fv[:, 0], "fv3d": fv[:, 1]}).unique(["feed_id", "item_id"], keep="first")


@click.command()
@click.option("--runs", default=str(HERE / "runs"), help="folder with <run>/submission.parquet of the 14 models")
@click.option("--weights", default=str(HERE.parent / "blend_weights.json"))
@click.option("--out", default=str(HERE.parent / "submission" / "honestfit-plus-folds5-fvrate.rebuilt.parquet"))
@click.option("--base-out", default=str(HERE.parent / "submission" / "honestfit-plus-folds5.rebuilt.parquet"), help="B, the blend after step 2 (no future-views correction)")
@click.option("--folds4-out", default=str(HERE.parent / "submission" / "honestfit-plus-folds.rebuilt.parquet"), help="the file of 2.12 (folds 0, 1, 3, 4), the input of the team blend")
@click.option("--check", default="", help="a saved file to compare the final score with (md5 and values)")
@click.option("--check-base", default="", help="a saved file to compare B with (md5 and values)")
@click.option("--check-folds4", default="", help="a saved file to compare the folds 0, 1, 3, 4 file with (md5 and values)")
def main(runs, weights, out, base_out, folds4_out, check, check_base, check_folds4):
    cfg = json.loads(Path(weights).read_text())
    runs = Path(runs)
    member = {}
    for name in sorted({r for rs in cfg["honest"]["families"].values() for r in rs} | set(cfg["folds"]["members"])):
        member[name] = z(pl.read_parquet(runs / name / "submission.parquet"))
    keys = next(iter(member.values())).select("feed_id", "item_id")
    assert all(f.select("feed_id", "item_id").equals(keys) for f in member.values()), "the models' test files have different rows"
    # 1. honest part (tools/scratch/honest_fit.py, test file): float32
    total = sum(cfg["honest"]["weights"][f] * np.mean([member[r]["z"].to_numpy() for r in rs], axis=0) for f, rs in cfg["honest"]["families"].items())
    honest = keys.with_columns(pl.Series("score", total.astype(np.float32)))
    # 2. + 0.5 z(fold mean) (make_submissions.py honestfit-plus-folds5): float32
    fold_mean = np.mean([member[r]["z"].to_numpy() for r in cfg["folds"]["members"]], axis=0)
    fold_z = z(keys.with_columns(pl.Series("score", fold_mean.astype(np.float32))))["z"].to_numpy()
    base = (z(honest)["z"].to_numpy() + cfg["folds"]["weight"] * fold_z).astype(np.float32)
    write(keys.with_columns(pl.Series("score", base)), Path(base_out), check_base)
    # 2'. the same with the four folds of 2.12 (make_submissions.py honestfit-plus-folds): the label-nets input of the team blend
    fold4 = np.mean([member[r]["z"].to_numpy() for r in cfg["folds"]["members_2dec"]], axis=0)
    fold4_z = z(keys.with_columns(pl.Series("score", fold4.astype(np.float32))))["z"].to_numpy()
    write(keys.with_columns(pl.Series("score", (z(honest)["z"].to_numpy() + cfg["folds"]["weight"] * fold4_z).astype(np.float32))), Path(folds4_out), check_folds4)
    best = keys.with_columns(pl.Series("score", base)).select("feed_id", "item_id", pl.col("score").cast(pl.Float64))
    # 3. future-views correction (tools/scratch/fv_correct.py, FVC_RATE=1)
    vf, tf = train_nn.cache_folder("val", None), train_nn.cache_folder("test", None)
    pool_val = np.sort(np.concatenate([np.load(vf / "timestamp.npy"), np.load(tf / "timestamp.npy")]).astype(np.int64))
    pool_test = np.sort(np.load(tf / "timestamp.npy").astype(np.int64))
    vt = np.load(vf / "timestamp.npy").astype(np.int64)
    ref = [float(np.median(np.searchsorted(pool_val, vt + w, side="right") - np.searchsorted(pool_val, vt, side="right"))) for w in (86400, 3 * 86400)]
    t = best.join(fviews_rows(tf, pool_test, ref), on=["feed_id", "item_id"], how="left")
    assert t.height == best.height and t["fv24"].null_count() == 0
    ratio = np.array(cfg["fviews"]["ratio"], dtype=np.float64)
    score = t["score"].to_numpy() + t.select("fv24", "fv3d").to_numpy().astype(np.float64) @ ratio
    write(t.select("feed_id", "item_id").with_columns(pl.Series("score", score.astype(np.float32))), Path(out), check)


def write(result: pl.DataFrame, out: Path, check: str):
    """Atomic zstd parquet (as make_submissions.py), md5, and the comparison with a saved file."""
    out.parent.mkdir(parents=True, exist_ok=True)
    result.write_parquet(f"{out}.partial", compression="zstd")
    os.replace(f"{out}.partial", out)
    md5 = hashlib.md5(out.read_bytes()).hexdigest()
    click.echo(f"{out}: {result.height} rows, md5 {md5}")
    if check:
        saved = pl.read_parquet(check).rename({"score": "saved"})
        both = result.join(saved, on=["feed_id", "item_id"], how="inner")
        assert both.height == result.height == saved.height
        d = (both["score"].cast(pl.Float64) - both["saved"].cast(pl.Float64)).abs().max()
        click.echo(f"against {check}: md5 {'EQUAL' if md5 == hashlib.md5(Path(check).read_bytes()).hexdigest() else 'different'}, max |diff| {d:.3g}")


if __name__ == "__main__":
    main()
