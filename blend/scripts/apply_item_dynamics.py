"""Add the item-dynamics term to a finished blend (run.json + val_scores.npy + test_scores.npy of a blend directory).

f5 is an item-level conversion-like counter: it slides down between contacts and jumps up after one, and it is refreshed
every few hours. So the value of f5 at a LATER appearance of the same item (any user, same split) tells whether contacts
happened after this impression. Per candidate, with `last` = the item's last strictly later appearance in the split:

    score += up · [f5(last) > f5] + down · [f5(last) < f5] + frozen · [f5(last) = f5 and t(last) − t >= 6 h]

Rows without a later appearance get 0. Val uses later val feeds only and test later test feeds only (test-wide aggregate).

    python -I scripts/apply_item_dynamics.py runs/blend-27-ssl7 runs/blend-29-ssl7-dyn --up 0.2 --down -0.05 --frozen -0.45
"""
import json
from pathlib import Path

import click
import numpy as np

from avito.io import Split
from avito.metric import ndcg_per_feed
from avito.submit import rank_scores, write_submission

FROZEN_SECONDS = 6 * 3600
SHORT_FROM, SHORT_TO = 900, 3 * 3600
ITEM_SHIFT = 33  # timestamps fit in 33 bits


def dynamics_term(split: Split, up: float, down: float, frozen: float, short_up: float = 0.0) -> tuple[np.ndarray, dict]:
    off = np.asarray(split.cand_off)
    item = np.asarray(split.cand_item).astype(np.int64)
    f5 = np.asarray(split.cand_f)[:, 4].astype(np.float64)
    t = np.repeat(np.asarray(split.timestamp).astype(np.int64), np.diff(off))
    key = item * (1 << ITEM_SHIFT) + t
    order = np.argsort(key, kind="stable")
    keys, f5s, ts = key[order], f5[order], t[order]
    first_later = np.searchsorted(keys, key, side="right")
    item_end = np.searchsorted(keys, (item + 1) * (1 << ITEM_SHIFT), side="left")
    has = item_end > first_later
    last = item_end - 1
    delta = np.where(has, f5s[np.maximum(last, 0)] - f5, 0.0)
    gap = np.where(has, ts[np.maximum(last, 0)] - t, 0)
    is_up, is_down = has & (delta > 0), has & (delta < 0)
    is_frozen = has & (delta == 0) & (gap >= FROZEN_SECONDS)
    term = up * is_up + down * is_down + frozen * is_frozen
    # short window: the first appearance >= 15 min later lies within 3 h and f5 went up (attribution to this impression)
    after15 = np.searchsorted(keys, key + SHORT_FROM, side="right")
    ok = (after15 < item_end)
    nxt = np.minimum(after15, len(keys) - 1)
    is_short_up = ok & (ts[nxt] - t <= SHORT_TO) & (f5s[nxt] > f5)
    term = term + short_up * is_short_up
    stats = {"later": float(has.mean()), "up": float(is_up.mean()), "down": float(is_down.mean()), "frozen": float(is_frozen.mean()),
             "short_up": float(is_short_up.mean())}
    return term, stats


@click.command()
@click.argument("blend_dir", type=click.Path(path_type=Path, exists=True))
@click.argument("out", type=click.Path(path_type=Path))
@click.option("--up", default=0.2, show_default=True)
@click.option("--down", default=-0.05, show_default=True)
@click.option("--frozen", default=-0.45, show_default=True)
@click.option("--short-up", default=0.0, show_default=True, help="extra weight when f5 rose within 15 min - 3 h after the impression")
def main(blend_dir: Path, out: Path, up: float, down: float, frozen: float, short_up: float):
    val, test = Split("data/compact/val"), Split("data/compact/test")
    voff, toff = np.asarray(val.cand_off), np.asarray(test.cand_off)
    odd = np.arange(len(voff) - 1) % 2 == 1
    target = np.asarray(val.cand_target)
    base = np.load(blend_dir / "val_scores.npy").astype(np.float64)
    term_val, stats_val = dynamics_term(val, up, down, frozen, short_up)
    term_test, stats_test = dynamics_term(test, up, down, frozen, short_up)
    score_val = base + term_val
    score_test = np.load(blend_dir / "test_scores.npy").astype(np.float64) + term_test  # the +100 leak rows stay on top
    before, after = ndcg_per_feed(voff, target, base), ndcg_per_feed(voff, target, score_val)
    out.mkdir(parents=True)
    np.save(out / "val_scores.npy", score_val.astype(np.float32))
    np.save(out / "test_scores.npy", score_test.astype(np.float32))
    np.save(out / "val_ndcg_per_feed.npy", after)
    write_submission(np.repeat(np.asarray(test.feed_id), np.diff(toff)), np.asarray(test.cand_item), rank_scores(toff, score_test),
                     out / "submission.parquet", Path("sample_submission.parquet"))
    report = {"blend": str(blend_dir), "up": up, "down": down, "frozen": frozen, "short_up": short_up,
              "val": float(after.mean()), "val_a": float(after[~odd].mean()), "val_b": float(after[odd].mean()),
              "val_before": float(before.mean()), "val_b_before": float(before[odd].mean()),
              "val_terms": stats_val, "test_terms": stats_test}
    (out / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
