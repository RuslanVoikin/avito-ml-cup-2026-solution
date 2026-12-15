"""Add the earlier-user-embedding term to a finished blend (run.json + val_scores.npy + test_scores.npy of a blend directory).

Per candidate (scripts/build_uprev.py, <udir>/{val,test}_u.npy): cosine of the candidate to the user embedding of the same
named user's latest EARLIER feed (30 % of val / 29 % of test feeds). term = lam · within-feed z of that cosine on covered
feeds (uncovered feeds 0), added to the blend's final scores. Val 2026-11-12: Gx + 0.08 → +0.0005 (a +0.0007 / b +0.0003),
G-hyb + 0.08 → +0.0003; --gate 1 keeps the term only in feeds whose current user embedding moved away from the earlier
one (cosine below the val median): Gx +0.0005 (a +0.0004 / b +0.0006).

    python -I scripts/apply_uprev.py runs/blend-41-g-hyb20-x runs/blend-41-g-hyb20-xu --lam 0.08
"""
import json
from pathlib import Path

import click
import numpy as np

from avito.io import Split
from avito.metric import ndcg_per_feed
from avito.submit import rank_scores, write_submission


def uprev_term(off: np.ndarray, x: np.ndarray, max_cos: float | None = None) -> np.ndarray:
    cnt = np.diff(off); feed = np.repeat(np.arange(len(cnt)), cnt)
    covered = x[:, 0] > 0
    if max_cos is not None:
        covered = covered & (x[:, 2] < max_cos)
    v = np.where(covered, x[:, 1].astype(np.float64), 0.0)
    m = np.bincount(feed, v, minlength=len(cnt)) / cnt
    c = v - m[feed]
    z = c / (np.sqrt(np.bincount(feed, c ** 2, minlength=len(cnt)) / cnt)[feed] + 1e-6)
    z[~covered] = 0.0
    return z


@click.command()
@click.argument("blend_dir", type=click.Path(path_type=Path, exists=True))
@click.argument("out", type=click.Path(path_type=Path))
@click.option("--lam", default=0.08, show_default=True)
@click.option("--udir", default="data/features_uprev", show_default=True)
@click.option("--gate", default=0, show_default=True, help="1: only feeds with cos(u_now, u_prev) below the val median")
def main(blend_dir: Path, out: Path, lam: float, udir: str, gate: int):
    val, test = Split("data/compact/val"), Split("data/compact/test")
    voff, toff = np.asarray(val.cand_off), np.asarray(test.cand_off)
    odd = np.arange(len(voff) - 1) % 2 == 1
    target = np.asarray(val.cand_target)
    xv, xt = np.load(f"{udir}/val_u.npy"), np.load(f"{udir}/test_u.npy")
    max_cos = None
    if gate:
        first = voff[:-1][np.diff(voff) > 0]
        max_cos = float(np.median(xv[first, 2][xv[first, 0] > 0]))  # one value per covered val feed
    base = np.load(blend_dir / "val_scores.npy").astype(np.float64)
    tv, tt = uprev_term(voff, xv, max_cos), uprev_term(toff, xt, max_cos)
    score_val = base + lam * tv
    score_test = np.load(blend_dir / "test_scores.npy").astype(np.float64) + lam * tt
    before, after = ndcg_per_feed(voff, target, base), ndcg_per_feed(voff, target, score_val)
    out.mkdir(parents=True)
    np.save(out / "val_scores.npy", score_val.astype(np.float32))
    np.save(out / "test_scores.npy", score_test.astype(np.float32))
    np.save(out / "val_ndcg_per_feed.npy", after)
    write_submission(np.repeat(np.asarray(test.feed_id), np.diff(toff)), np.asarray(test.cand_item), rank_scores(toff, score_test),
                     out / "submission.parquet", Path("sample_submission.parquet"))
    report = {"blend": str(blend_dir), "uprev_lam": lam, "udir": udir, "gate": gate, "gate_max_cos": max_cos,
              "val": float(after.mean()), "val_a": float(after[~odd].mean()), "val_b": float(after[odd].mean()),
              "val_before": float(before.mean()), "val_a_before": float(before[~odd].mean()), "val_b_before": float(before[odd].mean()),
              "val_covered_rows": float((tv != 0).mean()), "test_covered_rows": float((tt != 0).mean())}
    (out / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
