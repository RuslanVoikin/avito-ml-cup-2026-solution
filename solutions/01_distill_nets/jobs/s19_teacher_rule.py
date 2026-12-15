"""Teacher composition rule for teacher-12 (added 2026-11-11 ~13:50 UTC, BEFORE gen-11 finished).

Lesson of 2026-11-05: a teacher built only from the newest generation's long students beat the mixed teacher (newest +
older members) by +0.0008 for 4-epoch students. Pre-registered: the teacher = the newest generation only if the
within-feed z-mean of their honest val snapshots is at least as good as the z-mean with the older members added;
otherwise the mixed set. Prints the chosen run names (space separated) on stdout, the two NDCGs on stderr.
    python -I jobs/s19_teacher_rule.py --new nn-165,nn-166,nn-167,nn-168 --old nn-159,nn-162,nn-163 [--runs runs]
"""
import sys

import click
import numpy as np

from avito.io import Split
from avito.metric import ndcg_per_feed


@click.command()
@click.option("--new", "new", required=True)
@click.option("--old", "old", required=True)
@click.option("--runs", "runs_dir", default="runs", show_default=True)
@click.option("--val", "val_path", default="data/compact/val", show_default=True)
def main(new, old, runs_dir, val_path):
    new, old = new.split(","), old.split(",")
    val = Split(val_path)
    off, y = np.asarray(val.cand_off), np.asarray(val.cand_target)
    cnt = np.diff(off)
    feed = np.repeat(np.arange(len(cnt)), cnt)

    def z(x):
        x = x.astype(np.float64)
        c = x - (np.bincount(feed, x) / cnt)[feed]
        return c / (np.sqrt(np.bincount(feed, c ** 2) / cnt)[feed] + 1e-6)

    def ens(runs):
        return float(ndcg_per_feed(off, y, sum(z(np.load(f"{runs_dir}/{r}/val_scores_snap.npy")) for r in runs) / len(runs)).mean())

    a, b = ens(new), ens(old + new)
    choice = new if a >= b else old + new
    print(f"teacher rule: newest only {a:.5f} vs mixed {b:.5f} -> {'NEWEST' if a >= b else 'MIXED'}", file=sys.stderr)
    print(" ".join(choice))


if __name__ == "__main__":
    main()
