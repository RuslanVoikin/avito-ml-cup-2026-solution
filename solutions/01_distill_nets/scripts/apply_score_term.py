"""Add a per-row score as a post-hoc term to a finished blend (run.json + val_scores.npy + test_scores.npy): the score's
within-feed z, optionally with an extra slope on a row group (e.g. cold rows that have an exposure audience), weights
from the listwise softmax fit of scripts/apply_rich_dynamics.py on all val (blend score as an offset), cross-fitted gains
reported (8 random halves + the two val days). 2026-11-14, for the exposure-tower score.

    python -I scripts/apply_score_term.py runs/blend-47-b-rich runs/blend-53-b-rich-tower \
        --val-score runs/exptower_x/val_x.npy --test-score runs/exptower_x/test_x.npy \
        [--group-val G.npy --group-test G.npy]   (0/1 per row; adds z x group)
"""
import importlib.util
import json
from pathlib import Path

import click
import numpy as np

from avito.io import Split
from avito.metric import ndcg_per_feed
from avito.submit import rank_scores, write_submission

_spec = importlib.util.spec_from_file_location("rich", Path(__file__).with_name("apply_rich_dynamics.py"))
rich = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(rich)


def within_z(off: np.ndarray, v: np.ndarray) -> np.ndarray:
    size = np.diff(off); n = len(size); feed = np.repeat(np.arange(n), size)
    v = np.nan_to_num(v.astype(np.float64))
    mu = np.bincount(feed, v, n) / size; c = v - mu[feed]
    return c / (np.sqrt(np.bincount(feed, c * c, n) / size)[feed] + 1e-6)


@click.command()
@click.argument("blend_dir", type=click.Path(path_type=Path, exists=True))
@click.argument("out", type=click.Path(path_type=Path))
@click.option("--val-score", required=True)
@click.option("--test-score", required=True)
@click.option("--group-val", default="")
@click.option("--group-test", default="")
@click.option("--raw/--z", default=False, show_default=True, help="--raw: use the score files' columns as they are (already built features, e.g. [has, within-group z]) instead of one within-feed z")
def main(blend_dir: Path, out: Path, val_score: str, test_score: str, group_val: str, group_test: str, raw: bool):
    val, test = Split("data/compact/val"), Split("data/compact/test")
    voff, toff = np.asarray(val.cand_off), np.asarray(test.cand_off)
    y = np.asarray(val.cand_target).astype(np.float64)
    nfe = len(voff) - 1; odd = np.arange(nfe) % 2 == 1
    base_v = np.load(blend_dir / "val_scores.npy").astype(np.float64); base_t = np.load(blend_dir / "test_scores.npy").astype(np.float64)
    if raw:
        Fv = np.load(val_score).astype(np.float64); Ft = np.load(test_score).astype(np.float64)
        Xv, Xt = [Fv[:, j] for j in range(Fv.shape[1])], [Ft[:, j] for j in range(Ft.shape[1])]
        zv, zt = Xv[-1], Xt[-1]
    else:
        zv = within_z(voff, np.load(val_score)[:, 0]); zt = within_z(toff, np.load(test_score)[:, 0])
        Xv, Xt = [zv], [zt]
    if group_val:
        gv = np.load(group_val).astype(np.float64); gt = np.load(group_test).astype(np.float64)
        Xv.append(zv * gv); Xt.append(zt * gt)
    Xv, Xt = np.stack(Xv, 1), np.stack(Xt, 1)
    n0 = ndcg_per_feed(voff, y, base_v)
    ts = np.asarray(val.timestamp).astype(np.int64); day = np.where((ts - ts.min()) // 86400 >= 2, 2, 0)
    cross = []
    for seed in range(4):
        m = np.random.default_rng(100 + seed).random(nfe) < 0.5
        for fm, em in ((m, ~m), (~m, m)):
            w = rich.fit_weights(voff, y, base_v, Xv, fm)
            cross.append(float((ndcg_per_feed(voff, y, base_v + Xv @ w) - n0)[em].mean()))
    days = []
    for fd, ed in ((0, 2), (2, 0)):
        w = rich.fit_weights(voff, y, base_v, Xv, day == fd)
        days.append(float((ndcg_per_feed(voff, y, base_v + Xv @ w) - n0)[day == ed].mean()))
    w = rich.fit_weights(voff, y, base_v, Xv, np.ones(nfe, bool))
    sv, st = base_v + Xv @ w, base_t + Xt @ w  # the +100 leak rows stay on top
    after = ndcg_per_feed(voff, y, sv)
    out.mkdir(parents=True)
    np.save(out / "val_scores.npy", sv.astype(np.float32)); np.save(out / "test_scores.npy", st.astype(np.float32))
    np.save(out / "val_ndcg_per_feed.npy", after)
    write_submission(np.repeat(np.asarray(test.feed_id), np.diff(toff)), np.asarray(test.cand_item), rank_scores(toff, st),
                     out / "submission.parquet", Path("sample_submission.parquet"))
    report = {"blend": str(blend_dir), "val_score": val_score, "test_score": test_score, "group": group_val or None, "raw": raw,
              "weights": np.round(w, 4).tolist(), "val": float(after.mean()), "val_a": float(after[~odd].mean()),
              "val_b": float(after[odd].mean()), "val_before": float(n0.mean()),
              "cross_fitted_gain_8_halves": [round(g, 6) for g in cross], "cross_fitted_mean": float(np.mean(cross)),
              "day_splits": days}
    (out / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
