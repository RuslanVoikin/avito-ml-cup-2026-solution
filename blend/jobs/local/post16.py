"""Post-hoc terms on a group blend (scripts/blend_fixed.py output), one formula for val and test:
    score = z(group) + lam·z(sqrt(chg_dist)) + mu·z(views_t1) + kappa·z(it_ctr) + fp·z(log1p(future type-1 views))
            [+ 100·leak_later on test]
z = within-feed z-score (population std, as scripts/finalize_blend.py). Future views: val = other users' type-1 history
entries within 3 days after the feed (cached by fp_post.py), test = the rest of the test period (future_pop2.py).
    python post16.py runs/blend-16 runs/blend-16-x --lam 0.02 --mu 0.03 --kappa 0.02 --fp 0.04 --leak
"""
import json
from pathlib import Path

import click
import numpy as np
import polars as pl

from avito.io import Split
from avito.metric import ndcg_per_feed
from avito.submit import rank_scores, write_submission

S = Path("data/features_fp")


def within_z(off: np.ndarray, x: np.ndarray) -> np.ndarray:
    feed = np.repeat(np.arange(len(off) - 1), np.diff(off))
    counts = np.diff(off)
    x = np.nan_to_num(x.astype(np.float64))
    centered = x - (np.bincount(feed, x) / counts)[feed]
    return centered / (np.sqrt(np.bincount(feed, centered ** 2) / counts)[feed] + 1e-9)


def terms(split: str, off: np.ndarray) -> dict[str, np.ndarray]:
    chg = pl.read_parquet(f"data/features_chg16/{split}_chg.parquet")["chg_dist"].to_numpy()
    views = pl.read_parquet(f"data/features_views16/{split}_views.parquet")["views_t1"].to_numpy()
    c1 = pl.read_parquet(f"data/features/{split}_c1.parquet", columns=["it_ctr", "leak_later"])
    fut = np.load(S / ("val_future_type1_3d.npy" if split == "val" else "test_future_type1.npy")).astype(np.float64)
    return {"chg": within_z(off, np.sqrt(chg)), "views": within_z(off, views), "ctr": within_z(off, c1["it_ctr"].to_numpy()),
            "fp": within_z(off, np.log1p(fut)), "leak": c1["leak_later"].to_numpy().astype(np.float64)}


@click.command()
@click.argument("blend_dir", type=click.Path(path_type=Path, exists=True))
@click.argument("out", type=click.Path(path_type=Path))
@click.option("--lam", default=0.02, show_default=True)
@click.option("--mu", default=0.03, show_default=True)
@click.option("--kappa", default=0.0, show_default=True)
@click.option("--fp", default=0.0, show_default=True)
@click.option("--leak/--no-leak", default=True, show_default=True)
def main(blend_dir: Path, out: Path, lam, mu, kappa, fp, leak):
    val, test = Split("data/compact/val"), Split("data/compact/test")
    voff, toff = np.asarray(val.cand_off), np.asarray(test.cand_off)
    odd = np.arange(len(voff) - 1) % 2 == 1
    tv, tt = terms("val", voff), terms("test", toff)
    sv = within_z(voff, np.load(blend_dir / "val_scores.npy")) + lam * tv["chg"] + mu * tv["views"] + kappa * tv["ctr"] + fp * tv["fp"]
    st = within_z(toff, np.load(blend_dir / "test_scores.npy")) + lam * tt["chg"] + mu * tt["views"] + kappa * tt["ctr"] + fp * tt["fp"]
    if leak:
        st = st + 100 * tt["leak"]
    per_feed = ndcg_per_feed(voff, np.asarray(val.cand_target), sv)
    out.mkdir(parents=True)
    np.save(out / "val_scores.npy", sv.astype(np.float32))
    np.save(out / "test_scores.npy", st.astype(np.float32))
    np.save(out / "val_ndcg_per_feed.npy", per_feed)
    write_submission(np.repeat(np.asarray(test.feed_id), np.diff(toff)), np.asarray(test.cand_item), rank_scores(toff, st),
                     out / "submission.parquet", Path("sample_submission.parquet"))
    report = {"blend": str(blend_dir), "lam": lam, "mu": mu, "kappa": kappa, "fp": fp, "leak": leak,
              "val": float(per_feed.mean()), "val_a": float(per_feed[~odd].mean()), "val_b": float(per_feed[odd].mean())}
    (out / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
