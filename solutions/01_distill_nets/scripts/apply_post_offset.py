"""Add a constant offset to candidates that are listings created after the train cutoff (11-15 night).

    score += c · [listing age < time since the train cutoff]   (age from f4 by the round-5 anchors, cutoff = end of train16)

A PROBE of the label-shift hypothesis of 11-15: re-weighting val to a public-like share of feeds whose contact is a
post-cutoff listing explained the model-side changes better while the label-free
covariate version did not → test may carry relatively more contacts on post-cutoff listings than val. B is calibrated on val
(realised / expected 1.04 / 1.03, val-optimal c 0 … +0.05): under H0 (val calibration holds) the effect is the plain val delta
(c 0.1: −0.0003), under H1 (shift as in the outcome re-weighting) the offset helps. Not tuned on val; one pre-registered c.

    python -I scripts/apply_post_offset.py runs/blend-45-b-multi-hyb20-x runs/blend-63-b-post010 --c 0.1
"""
import json
from pathlib import Path

import click
import numpy as np

from avito.io import Split
from avito.metric import ndcg_per_feed
from avito.submit import rank_scores, write_submission

F4_ANCHOR = np.array([0.0, 0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 0.90, 1.0])
LOG_AGE_DAYS = np.log(np.array([0.01, 0.11, 0.52, 2.25, 6.2, 30.0, 124.0, 588.0, 3000.0]))


def post_cutoff(split: Split, cutoff: int) -> np.ndarray:
    off = np.asarray(split.cand_off); t = np.repeat(np.asarray(split.timestamp).astype(np.int64), np.diff(off))
    f4 = np.asarray(split.cand_f)[:, 3].astype(np.float64)
    age = np.exp(np.interp(np.nan_to_num(f4, nan=0.5), F4_ANCHOR, LOG_AGE_DAYS))
    return (age < (t - cutoff) / 86400.0) & ~np.isnan(f4)


@click.command()
@click.argument("blend_dir", type=click.Path(path_type=Path, exists=True))
@click.argument("out", type=click.Path(path_type=Path))
@click.option("--c", "c", default=0.1, show_default=True)
@click.option("--cutoff-split", default="data/compact/train16", show_default=True)
def main(blend_dir: Path, out: Path, c: float, cutoff_split: str):
    cutoff = int(np.load(f"{cutoff_split}/timestamp.npy").max())
    val, test = Split("data/compact/val"), Split("data/compact/test")
    voff, toff = np.asarray(val.cand_off), np.asarray(test.cand_off)
    pv, pt = post_cutoff(val, cutoff), post_cutoff(test, cutoff)
    sv = np.load(blend_dir / "val_scores.npy").astype(np.float64) + c * pv
    st = np.load(blend_dir / "test_scores.npy").astype(np.float64) + c * pt
    y = np.asarray(val.cand_target)
    per_feed = ndcg_per_feed(voff, y, sv); before = ndcg_per_feed(voff, y, np.load(blend_dir / "val_scores.npy").astype(np.float64))
    odd = np.arange(len(voff) - 1) % 2 == 1
    out.mkdir(parents=True)
    np.save(out / "val_scores.npy", sv.astype(np.float32)); np.save(out / "test_scores.npy", st.astype(np.float32))
    np.save(out / "val_ndcg_per_feed.npy", per_feed)
    write_submission(np.repeat(np.asarray(test.feed_id), np.diff(toff)), np.asarray(test.cand_item), rank_scores(toff, st),
                     out / "submission.parquet", Path("sample_submission.parquet"))
    report = {"blend": str(blend_dir), "post_offset": c, "cutoff": cutoff, "val_post_rows": float(pv.mean()), "test_post_rows": float(pt.mean()),
              "val": float(per_feed.mean()), "val_a": float(per_feed[~odd].mean()), "val_b": float(per_feed[odd].mean()),
              "val_before": float(before.mean())}
    (out / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
