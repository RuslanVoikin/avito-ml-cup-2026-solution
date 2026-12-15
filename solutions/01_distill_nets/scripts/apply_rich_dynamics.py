"""Rich f5-dynamics term for a finished blend: a learned linear function of the item's f5 trajectory in the same split, in
place of the 4-indicator rule of scripts/apply_item_dynamics.py (2026-11-14).

Columns (scripts/build_f5dyn.py, pool = the split itself, 4-day window) and expansions, 15 in all:
  up / down / frozen / short-up (the rule's indicators), equal-and-not-frozen, up and down x |delta f5| >= 0.05,
  up and down x log1p(hours to the last later appearance) / 5, log1p(number of later appearances) / 3,
  any later appearance x log-gap, f5 now vs the item's PREVIOUS appearance (rose / fell) and its interactions with up / down.
The weights come from a listwise softmax fit on val (targets as weights, the blend score as an offset with its own scale,
L2 1e-4); `--fit-half a|b|all`. Val evidence (B's pre-dynamics blend, 2026-11-14): cross-fitted over 8 random feed halves
+0.00132 vs the fixed rule +0.00095 and the refitted 4-indicator form +0.00084 (rich - 4-indicator > 0 on all 8, mean
+0.00048); fit on val day 0 -> day 2 +0.00129 (rule +0.00073), day 2 -> day 0 +0.00130 (rule +0.00115). About half of the
extra comes from the previous-appearance columns (past information the students do not see).

    python -I scripts/apply_rich_dynamics.py runs/blend-45-b-multi-hyb20-x-base runs/blend-47-b-rich [--fit-half all]
"""
import importlib.util
import json
from pathlib import Path

import click
import numpy as np
import torch

from avito.io import Split
from avito.metric import ndcg_per_feed
from avito.submit import rank_scores, write_submission

NAMES = ("up", "down", "frozen", "short_up", "equal", "up_big", "down_big", "up_gap", "down_gap", "cnt", "gap",
         "prev_rose", "prev_fell", "up_prev_rose", "down_prev_fell")


def _build_f5dyn():
    spec = importlib.util.spec_from_file_location("build_f5dyn", Path(__file__).with_name("build_f5dyn.py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def rich_columns(path: str, window_days: float = 4.0, prev_split: str | None = None) -> tuple[np.ndarray, dict]:
    """prev_split: an EARLIER split of the same logging density (~300 feeds / h: train16 for val, val for test) added to
    the pool, so rows at the start of a period also find a previous appearance; later appearances are unchanged."""
    mod = _build_f5dyn()
    item, t, f5, _ = mod.rows_of(path)
    window = int(window_days * 86400)
    pi, pt, pf = item, t, f5
    if prev_split:
        qi, qt, qf, _ = mod.rows_of(prev_split)
        keep = (qt >= t.min() - window) & (qt < t.min())
        pi, pt, pf = np.r_[qi[keep], item], np.r_[qt[keep], t], np.r_[qf[keep], f5]
    x, stats = mod.features(item, t, f5, pi, pt, pf, window)
    x = x.astype(np.float64)
    has, up, down, frozen, gap, short, cnt, prev, d = (x[:, k] for k in range(9))
    big = (np.abs(d) >= 0.5).astype(np.float64)
    cols = np.stack([up, down, frozen, short, has * (1 - up - down - frozen), up * big, down * big, up * gap, down * gap,
                     has * cnt, has * gap, (prev > 0) * 1.0, (prev < 0) * 1.0, up * (prev > 0), down * (prev < 0)], 1)
    return cols, stats


def fit_weights(off: np.ndarray, target: np.ndarray, base: np.ndarray, F: np.ndarray, feed_mask: np.ndarray, l2: float = 1e-4):
    """Listwise softmax over the feeds of feed_mask: score = a * base + F @ w; returns w / a (in units of the blend score)."""
    feed = np.repeat(np.arange(len(off) - 1), np.diff(off))
    idx = np.flatnonzero(feed_mask[feed])
    uniq, f_local = np.unique(feed[idx], return_inverse=True)
    tb = torch.tensor(base[idx]); tF = torch.tensor(F[idx]); tt = torch.tensor(target[idx]); fi = torch.tensor(f_local)
    nf = len(uniq)
    tsum = torch.zeros(nf, dtype=torch.float64).index_add_(0, fi, tt)
    use = tsum > 0
    a = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    w = torch.zeros(F.shape[1], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([a, w], lr=1, max_iter=300, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        s = a * tb + tF @ w
        m = torch.full((nf,), -1e30, dtype=torch.float64).scatter_reduce(0, fi, s.detach(), "amax")
        lse = torch.log(torch.zeros(nf, dtype=torch.float64).index_add_(0, fi, torch.exp(s - m[fi]))) + m
        ll = torch.zeros(nf, dtype=torch.float64).index_add_(0, fi, tt * s) - tsum * lse
        loss = -(ll[use] / tsum[use]).mean() + l2 * (w ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return (w / a).detach().numpy()


@click.command()
@click.argument("blend_dir", type=click.Path(path_type=Path, exists=True))
@click.argument("out", type=click.Path(path_type=Path))
@click.option("--fit-half", type=click.Choice(["all", "a", "b"]), default="all", show_default=True)
@click.option("--prev-pools", is_flag=True, help="previous appearances also in the previous split: train16 for val, val for test "
              "(val 2026-11-14: day 2 -> day 0 +0.00052, 8 halves +0.00025 mean but min -0.00043: borderline, separate probe)")
def main(blend_dir: Path, out: Path, fit_half: str, prev_pools: bool):
    val, test = Split("data/compact/val"), Split("data/compact/test")
    voff, toff = np.asarray(val.cand_off), np.asarray(test.cand_off)
    odd = np.arange(len(voff) - 1) % 2 == 1
    target = np.asarray(val.cand_target).astype(np.float64)
    base = np.load(blend_dir / "val_scores.npy").astype(np.float64)
    F_val, stats_val = rich_columns("data/compact/val", prev_split="data/compact/train16" if prev_pools else None)
    F_test, stats_test = rich_columns("data/compact/test", prev_split="data/compact/val" if prev_pools else None)
    mask = {"all": np.ones(len(odd), bool), "a": ~odd, "b": odd}[fit_half]
    w = fit_weights(voff, target, base, F_val, mask)
    cross = {}
    for fit_name, fit_mask, eval_mask in (("a->b", ~odd, odd), ("b->a", odd, ~odd)):
        wc = fit_weights(voff, target, base, F_val, fit_mask)
        before = ndcg_per_feed(voff, target, base)
        cross[fit_name] = float((ndcg_per_feed(voff, target, base + F_val @ wc) - before)[eval_mask].mean())
    score_val = base + F_val @ w
    score_test = np.load(blend_dir / "test_scores.npy").astype(np.float64) + F_test @ w  # the +100 leak rows stay on top
    before, after = ndcg_per_feed(voff, target, base), ndcg_per_feed(voff, target, score_val)
    out.mkdir(parents=True)
    np.save(out / "val_scores.npy", score_val.astype(np.float32))
    np.save(out / "test_scores.npy", score_test.astype(np.float32))
    np.save(out / "val_ndcg_per_feed.npy", after)
    write_submission(np.repeat(np.asarray(test.feed_id), np.diff(toff)), np.asarray(test.cand_item), rank_scores(toff, score_test),
                     out / "submission.parquet", Path("sample_submission.parquet"))
    report = {"blend": str(blend_dir), "fit_half": fit_half, "prev_pools": prev_pools, "weights": dict(zip(NAMES, np.round(w, 4).tolist())),
              "val": float(after.mean()), "val_a": float(after[~odd].mean()), "val_b": float(after[odd].mean()),
              "val_before": float(before.mean()), "val_b_before": float(before[odd].mean()),
              "cross_fitted_gain": cross, "val_terms": stats_val, "test_terms": stats_test,
              "test_term_sd": float((F_test @ w).std()), "val_term_sd": float((F_val @ w).std())}
    (out / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
