"""Shrunk pooled evidence for a paired comparison of two blends: what the difference is worth on PRIVATE.

scripts/pool_evidence.py pools val and public one to one. The history of 12 submitted pairs (2026-11-13, runs/EXPERIMENTS.md
"Research round 9") shows that this overstates changes that were CHOSEN on val: only a small part
of the val difference carries over. Three corrections, all visible in the output:

  1. selection — a change picked as the best of K variants screened on val carries the null bonus
     se_val · sqrt(1 − rho) · E[max of K standard normals] (rho = correlation between the variants' gains, default 0.5);
     it is subtracted from the val difference. K = 1 for a change fixed in advance.
  2. prior — true effects of member-set changes and of screened post-hoc terms are small: N(0, tau²), tau = 0.0003
     (close to what the 12 pairs give; a prior, not a law: a step above 3 se is printed unshrunk too).
  3. public — enters only if the pair was really submitted, with se = per-feed sd / sqrt(8550).
     Do NOT pass public for changes of the test-period layer (f5 dynamics, views, fp): the share of rows with a later
     appearance is 24 % on public but 13 % on private and 9 % on val, so public is the odd regime there.

    python -I scripts/pool_evidence_shrunk.py runs/blend-41-g-hyb20-xu runs/blend-41-g-hyb20-x --k 60 --public PUBLIC_A PUBLIC_B
"""
import click
import numpy as np
from scipy.stats import norm

PUBLIC_FEEDS, PRIVATE_FEEDS = 8550, 20045


def expected_max(k: int) -> float:
    """E[max of k independent standard normals]."""
    if k <= 1:
        return 0.0
    x = np.linspace(-8.0, 8.0, 32001)
    return float(np.sum(x * k * norm.pdf(x) * norm.cdf(x) ** (k - 1)) * (x[1] - x[0]))


@click.command()
@click.argument("a_dir")
@click.argument("b_dir")
@click.option("--k", default=1, show_default=True, help="number of variants screened on val before A was picked")
@click.option("--rho", default=0.5, show_default=True, help="correlation between the val gains of the screened variants")
@click.option("--tau", default=0.0003, show_default=True, help="prior sd of the true effect")
@click.option("--public", nargs=2, type=float, default=None, help="public scores of A and B (only if both were submitted)")
def main(a_dir: str, b_dir: str, k: int, rho: float, tau: float, public: tuple[float, float] | None) -> None:
    d = np.load(f"{a_dir}/val_ndcg_per_feed.npy") - np.load(f"{b_dir}/val_ndcg_per_feed.npy")
    odd = np.arange(len(d)) % 2 == 1
    sd = d.std()
    se_v, se_p, se_r = sd / np.sqrt(len(d)), sd / np.sqrt(PUBLIC_FEEDS), sd / np.sqrt(PRIVATE_FEEDS)
    bonus = se_v * np.sqrt(1.0 - rho) * expected_max(k)
    val = d.mean() - bonus
    num, prec = val / se_v ** 2, tau ** -2 + se_v ** -2
    flat_num, flat_prec = val / se_v ** 2, se_v ** -2
    print(f"{a_dir} - {b_dir}")
    print(f"  val     {d.mean():+.5f} ± {se_v:.5f}  (a {d[~odd].mean():+.5f} / b {d[odd].mean():+.5f}; t {d.mean() / se_v:+.1f})")
    print(f"  best-of-{k} null bonus {bonus:+.5f} -> corrected val {val:+.5f}")
    if public:
        pub = public[0] - public[1]
        num, prec = num + pub / se_p ** 2, prec + se_p ** -2
        flat_num, flat_prec = flat_num + pub / se_p ** 2, flat_prec + se_p ** -2
        print(f"  public  {pub:+.5f} ± {se_p:.5f}  (corrected val vs public disagree by {(val - pub) / np.hypot(se_v, se_p):+.1f} sd)")
    mean, post_sd = num / prec, prec ** -0.5
    print(f"  pooled, no prior          {flat_num / flat_prec:+.5f} ± {flat_prec ** -0.5:.5f}")
    print(f"  posterior (tau {tau:.4f})   {mean:+.5f} ± {post_sd:.5f}   P(effect > 0) = {norm.cdf(mean / post_sd):.2f}")
    print(f"  private difference to expect: {mean:+.5f} ± {np.hypot(post_sd, se_r):.5f} (its own noise ± {se_r:.5f})")
    if val > 3 * se_v:
        print("  note: the corrected val step is above 3 se — the small-effect prior over-shrinks it; read the 'no prior' line")


if __name__ == "__main__":
    main()
