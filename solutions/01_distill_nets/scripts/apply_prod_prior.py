"""Add the production-prior term to a finished blend (run.json + val_scores.npy + test_scores.npy of a blend directory).

Production prior (2026-11-14): the item's mean within-feed display-position percentile (0 = first shown) over
PRODUCTION-ordered train feeds (P(randomized) < 0.1 from runs/randp, M >= 10), shrunk toward 0.5 with k pseudo-appearances
— Avito's own ranker's opinion of the listing (seller quality, price, distance: inputs we do not have), past data only, no
labels. Per row: sum / count in <prior_dir>/{val,test}_{sum,cnt}.npy (runs/prod_rank_prior2.py on the box). term = lam ·
within-feed z(−prior) added to the blend's final scores (the +100 test leak rows stay on top). Val: B-lite + 0.03 (k 5)
→ +0.00067 ± 0.00032 (a +0.00035 / b +0.00099; λ chosen 0.03 by both halves), log-rank t +0.84.

    python -I scripts/apply_prod_prior.py runs/blend-46-b-lite runs/blend-46-b-lite-pp --lam 0.03 --k 5
"""
import json
from pathlib import Path

import click
import numpy as np

from avito.io import Split
from avito.metric import ndcg_per_feed
from avito.submit import rank_scores, write_submission


def prior_term(off: np.ndarray, s: np.ndarray, c: np.ndarray, k: float) -> np.ndarray:
    cnt = np.diff(off); feed = np.repeat(np.arange(len(cnt)), cnt)
    x = -((s + 0.5 * k) / (c + k))
    m = np.bincount(feed, x, minlength=len(cnt)) / cnt
    d = x - m[feed]
    return d / (np.sqrt(np.bincount(feed, d ** 2, minlength=len(cnt)) / cnt)[feed] + 1e-9)


@click.command()
@click.argument("blend_dir", type=click.Path(path_type=Path, exists=True))
@click.argument("out", type=click.Path(path_type=Path))
@click.option("--lam", default=0.03, show_default=True)
@click.option("--k", "k", default=5.0, show_default=True)
@click.option("--prior-dir", default="runs/prodprior", show_default=True)
def main(blend_dir: Path, out: Path, lam: float, k: float, prior_dir: str):
    val, test = Split("data/compact/val"), Split("data/compact/test")
    voff, toff = np.asarray(val.cand_off), np.asarray(test.cand_off)
    odd = np.arange(len(voff) - 1) % 2 == 1
    target = np.asarray(val.cand_target)
    tv = prior_term(voff, np.load(f"{prior_dir}/val_sum.npy"), np.load(f"{prior_dir}/val_cnt.npy"), k)
    tt = prior_term(toff, np.load(f"{prior_dir}/test_sum.npy"), np.load(f"{prior_dir}/test_cnt.npy"), k)
    base = np.load(blend_dir / "val_scores.npy").astype(np.float64)
    score_val = base + lam * tv
    score_test = np.load(blend_dir / "test_scores.npy").astype(np.float64) + lam * tt
    before, after = ndcg_per_feed(voff, target, base), ndcg_per_feed(voff, target, score_val)
    out.mkdir(parents=True)
    np.save(out / "val_scores.npy", score_val.astype(np.float32))
    np.save(out / "test_scores.npy", score_test.astype(np.float32))
    np.save(out / "val_ndcg_per_feed.npy", after)
    write_submission(np.repeat(np.asarray(test.feed_id), np.diff(toff)), np.asarray(test.cand_item), rank_scores(toff, score_test),
                     out / "submission.parquet", Path("sample_submission.parquet"))
    report = {"blend": str(blend_dir), "prod_prior_lam": lam, "prod_prior_k": k, "prior_dir": prior_dir,
              "val": float(after.mean()), "val_a": float(after[~odd].mean()), "val_b": float(after[odd].mean()),
              "val_before": float(before.mean()), "val_a_before": float(before[~odd].mean()), "val_b_before": float(before[odd].mean()),
              "val_rows_seen": float((np.load(f"{prior_dir}/val_cnt.npy") > 0).mean()), "test_rows_seen": float((np.load(f"{prior_dir}/test_cnt.npy") > 0).mean())}
    (out / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
