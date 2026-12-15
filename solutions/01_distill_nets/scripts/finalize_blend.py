"""Add the post-hoc terms to a blend run: listing change (scripts/build_item_change.py), past views of the item by
other users (scripts/build_item_views.py) and, optionally, the leak.

    python -I scripts/finalize_blend.py --blend runs/blend-09 --chg-dir data/features --out runs/blend-09-chg
    python -I scripts/finalize_blend.py --blend runs/blend-09 --chg-dir data/features --leak \
        --out runs/blend-09-chg-leak

score = z(blend) + lam · z(sqrt(chg_dist)) + mu · z(views_t1) [+ 100 · leak_later], z = within-feed z-score. lam and mu
are chosen on val_a (even feeds) from --lams / --mus and reported on val_b (odd feeds); both terms only use earlier
data (val ← train, test ← train + val), the leak term uses later feeds of the same user.
"""

import json
from pathlib import Path

import click
import numpy as np
import polars as pl

from avito.io import Split
from avito.metric import ndcg_per_feed, paired_bootstrap
from avito.submit import rank_scores, write_submission


def within_z(off: np.ndarray, x: np.ndarray) -> np.ndarray:
    feed = np.repeat(np.arange(len(off) - 1), np.diff(off))
    counts = np.diff(off)
    mean = np.bincount(feed, x) / counts
    centered = x - mean[feed]
    return centered / (np.sqrt(np.bincount(feed, centered ** 2) / counts)[feed] + 1e-9)


@click.command()
@click.option("--blend", "blend_dir", type=click.Path(path_type=Path, exists=True), required=True)
@click.option("--chg-dir", type=click.Path(path_type=Path, exists=True), required=True,
              help="dir with val_chg.parquet and test_chg.parquet")
@click.option("--lams", default="0,0.02,0.03,0.04,0.05,0.06,0.08", show_default=True)
@click.option("--views-dir", type=click.Path(path_type=Path, exists=True),
              help="dir with val_views.parquet and test_views.parquet")
@click.option("--mus", default="0,0.03,0.05,0.06,0.08", show_default=True)
@click.option("--leak/--no-leak", default=False, show_default=True)
@click.option("--val", "val_path", default="data/compact/val", show_default=True)
@click.option("--test", "test_path", default="data/compact/test", show_default=True)
@click.option("--sample", default="sample_submission.parquet", show_default=True)
@click.option("--out", type=click.Path(path_type=Path), required=True)
def main(blend_dir: Path, chg_dir: Path, lams: str, views_dir, mus: str, leak: bool, val_path, test_path, sample,
         out: Path):
    if out.exists():
        raise click.ClickException(f"{out} exists")
    val, test = Split(val_path), Split(test_path)
    voff, toff = np.asarray(val.cand_off), np.asarray(test.cand_off)
    y = np.asarray(val.cand_target).astype(float)
    odd = np.arange(len(voff) - 1) % 2 == 1
    vz = within_z(voff, np.load(blend_dir / "val_scores.npy").astype(np.float64))
    def column(path: Path, name: str) -> np.ndarray:
        return pl.read_parquet(path)[name].to_numpy().astype(np.float64)

    vchg = within_z(voff, np.sqrt(column(chg_dir / "val_chg.parquet", "chg_dist")))
    vviews = within_z(voff, column(views_dir / "val_views.parquet", "views_t1")) if views_dir else np.zeros_like(vz)
    base = ndcg_per_feed(voff, y, vz)
    results = []
    for lam in (float(x) for x in lams.split(",")):
        for mu in ((float(x) for x in mus.split(",")) if views_dir else (0.0,)):
            pf = ndcg_per_feed(voff, y, vz + lam * vchg + mu * vviews)
            results.append({"lam": lam, "mu": mu, "val": pf.mean(), "val_a": pf[~odd].mean(), "val_b": pf[odd].mean(),
                            "per_feed": pf})
            print(f"lam {lam:.3f} mu {mu:.3f}: val {pf.mean():.5f}  val_a {pf[~odd].mean():.5f}  "
                  f"val_b {pf[odd].mean():.5f}", flush=True)
    best = max(results, key=lambda r: r["val_a"])
    check = paired_bootstrap(best["per_feed"], base)
    print(f"chosen on val_a: lam {best['lam']} mu {best['mu']} → val {best['val']:.5f} "
          f"(vs blend {base.mean():.5f}: {check['diff']:+.5f}, "
          f"ci {check['ci95'][0]:+.4f}…{check['ci95'][1]:+.4f}), val_b {best['val_b']:.5f} vs {base[odd].mean():.5f}")
    tz = within_z(toff, np.load(blend_dir / "test_scores.npy").astype(np.float64))
    tchg = within_z(toff, np.sqrt(column(chg_dir / "test_chg.parquet", "chg_dist")))
    score = tz + best["lam"] * tchg
    if views_dir:
        score = score + best["mu"] * within_z(toff, column(views_dir / "test_views.parquet", "views_t1"))
    n_leak = 0
    if leak:
        leak_later = pl.read_parquet("data/features/test_c1.parquet", columns=["leak_later"])["leak_later"].to_numpy()
        score = score + 100 * leak_later.astype(np.float64)
        n_leak = int((leak_later > 0).sum())
    out.mkdir(parents=True)
    np.save(out / "test_scores.npy", score.astype(np.float32))
    np.save(out / "val_scores.npy", (vz + best["lam"] * vchg + best["mu"] * vviews).astype(np.float32))
    np.save(out / "val_ndcg_per_feed.npy", best["per_feed"])
    write_submission(np.repeat(np.asarray(test.feed_id), np.diff(toff)), np.asarray(test.cand_item),
                     rank_scores(toff, score), out / "submission.parquet", Path(sample))
    (out / "run.json").write_text(json.dumps({
        "blend": str(blend_dir), "chg_dir": str(chg_dir), "views_dir": str(views_dir or ""), "lam": best["lam"],
        "mu": best["mu"], "val": best["val"], "val_a": best["val_a"],
        "val_b": best["val_b"], "blend_val": base.mean(), "leak": leak, "leak_candidates": n_leak,
    }, indent=2) + "\n")
    print(f"wrote {out}/submission.parquet", flush=True)


if __name__ == "__main__":
    main()
