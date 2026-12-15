"""Add the exposure-history term to a finished blend (run.json + val_scores.npy + test_scores.npy of a blend directory).

Per candidate (scripts/build_exposure.py, <xdir>/{val,test}_x.npy): d = max content cosine to previously shown items the
user INTERACTED with − max cosine to previously shown items the user SKIPPED (earlier feeds of the same named user; 30 % of
val / test feeds). term = lam · within-feed z(d) on covered feeds (rows without d get the feed mean, uncovered feeds 0),
added to the blend's final scores (the +100 leak rows stay on top). Val 2026-11-12: G-hyb + 0.05 → +0.00025 / +0.00026.

    python -I scripts/apply_exposure.py runs/blend-41-g-hyb20 runs/blend-41-g-hyb20-x --lam 0.05
"""
import json
from pathlib import Path

import click
import numpy as np

from avito.io import Split
from avito.metric import ndcg_per_feed
from avito.submit import rank_scores, write_submission


def exposure_term(off: np.ndarray, x: np.ndarray) -> np.ndarray:
    cnt = np.diff(off); feed = np.repeat(np.arange(len(cnt)), cnt)
    ok = (x[:, 0] > 0) & (x[:, 2] > 0)
    covered = np.bincount(feed, x[:, 4] > 0, minlength=len(cnt)) > 0
    d = np.where(ok, x[:, 3].astype(np.float64) - x[:, 1].astype(np.float64), np.nan)
    s = np.bincount(feed, np.nan_to_num(d), minlength=len(cnt)); k = np.bincount(feed, ok, minlength=len(cnt))
    mean = s / np.maximum(k, 1)
    v = np.where(ok, d, mean[feed])
    m = np.bincount(feed, v, minlength=len(cnt)) / cnt
    c = v - m[feed]
    z = c / (np.sqrt(np.bincount(feed, c ** 2, minlength=len(cnt)) / cnt)[feed] + 1e-6)
    z[~covered[feed]] = 0.0
    return np.nan_to_num(z)


@click.command()
@click.argument("blend_dir", type=click.Path(path_type=Path, exists=True))
@click.argument("out", type=click.Path(path_type=Path))
@click.option("--lam", default=0.05, show_default=True)
@click.option("--xdir", default="data/features_exposure", show_default=True)
def main(blend_dir: Path, out: Path, lam: float, xdir: str):
    val, test = Split("data/compact/val"), Split("data/compact/test")
    voff, toff = np.asarray(val.cand_off), np.asarray(test.cand_off)
    odd = np.arange(len(voff) - 1) % 2 == 1
    target = np.asarray(val.cand_target)
    base = np.load(blend_dir / "val_scores.npy").astype(np.float64)
    tv = exposure_term(voff, np.load(f"{xdir}/val_x.npy")); tt = exposure_term(toff, np.load(f"{xdir}/test_x.npy"))
    score_val = base + lam * tv
    score_test = np.load(blend_dir / "test_scores.npy").astype(np.float64) + lam * tt
    before, after = ndcg_per_feed(voff, target, base), ndcg_per_feed(voff, target, score_val)
    out.mkdir(parents=True)
    np.save(out / "val_scores.npy", score_val.astype(np.float32))
    np.save(out / "test_scores.npy", score_test.astype(np.float32))
    np.save(out / "val_ndcg_per_feed.npy", after)
    write_submission(np.repeat(np.asarray(test.feed_id), np.diff(toff)), np.asarray(test.cand_item), rank_scores(toff, score_test),
                     out / "submission.parquet", Path("sample_submission.parquet"))
    report = {"blend": str(blend_dir), "exposure_lam": lam, "xdir": xdir,
              "val": float(after.mean()), "val_a": float(after[~odd].mean()), "val_b": float(after[odd].mean()),
              "val_before": float(before.mean()), "val_a_before": float(before[~odd].mean()), "val_b_before": float(before[odd].mean()),
              "val_covered_rows": float((tv != 0).mean()), "test_covered_rows": float((tt != 0).mean())}
    (out / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
