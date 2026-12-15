"""Pooled val + public evidence for a paired comparison of two blends (inverse-variance weighting).

The per-feed sd of the val NDCG difference between the two blends sets both standard errors: val over its 14,423 feeds,
public over its ~8,550 scored feeds (the public part of test after the last-feed-per-user rule). Public scores come from
the LB (2026-11-11 lesson: blends with different members have public se ≈ 0.0006-0.0008, val se ≈ 0.0004-0.0006).

    python -I scripts/pool_evidence.py runs/blend-37-g11 PUBLIC_A runs/blend-37-g5-g11 PUBLIC_B
"""
import sys

import numpy as np

PUBLIC_FEEDS = 8550


def main(a_dir: str, a_pub: float, b_dir: str, b_pub: float) -> None:
    d = np.load(f"{a_dir}/val_ndcg_per_feed.npy") - np.load(f"{b_dir}/val_ndcg_per_feed.npy")
    odd = np.arange(len(d)) % 2 == 1
    se_v, se_p = d.std() / np.sqrt(len(d)), d.std() / np.sqrt(PUBLIC_FEEDS)
    pub = a_pub - b_pub
    w_v, w_p = se_v ** -2, se_p ** -2
    pooled, se = (d.mean() * w_v + pub * w_p) / (w_v + w_p), (w_v + w_p) ** -0.5
    print(f"{a_dir} - {b_dir}")
    print(f"  val    {d.mean():+.5f} ± {se_v:.5f}  (a {d[~odd].mean():+.5f} / b {d[odd].mean():+.5f})")
    print(f"  public {pub:+.5f} ± {se_p:.5f}")
    print(f"  pooled {pooled:+.5f} ± {se:.5f}  (z {pooled / se:+.1f}); val vs public disagree by {(d.mean() - pub) / np.hypot(se_v, se_p):+.1f} sd")


if __name__ == "__main__":
    a, ap, b, bp = sys.argv[1:5]
    main(a, float(ap), b, float(bp))
