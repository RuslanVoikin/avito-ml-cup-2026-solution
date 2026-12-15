"""Contact audience: an item placed by the users who CONTACTED it in train feeds (labels), not by who has it in a history.
For the val candidates only: coverage (share of candidates whose item got >= 1 contact in train feeds) and the within-feed
AUC of cos(user, mean unit user embedding of the item's train contacters), next to the plain history audience as a
reference on the same rows. Val labels are never used for the vectors (train labels only), so there is no leak on val;
a training feature would need leave-one-out for train feeds.

    python -I scripts/contact_audience_check.py data/compact/val runs/aud_model data/compact/train_000_063 ...
"""
import sys
import time

import numpy as np

from avito.io import Split

sys.path.insert(0, "scripts")
from audience_coverage_check import within_feed_auc  # noqa: E402


def unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)


def main(val_path: str, aud_dir: str, train: list[str]) -> None:
    started = time.time()
    val = Split(val_path)
    off = np.asarray(val.cand_off)
    item = np.asarray(val.cand_item).astype(np.int64)
    target = np.asarray(val.cand_target)
    feed = np.repeat(np.arange(len(off) - 1), np.diff(off))
    users = unit(val.user_emb)
    keys = np.unique(item[item > 0])
    sums = np.zeros((len(keys), users.shape[1]), np.float32)
    counts = np.zeros(len(keys), np.int64)
    shown = np.zeros(len(keys), np.int64)
    for path in train:
        split = Split(path)
        t_off = np.asarray(split.cand_off)
        t_feed = np.repeat(np.arange(len(t_off) - 1), np.diff(t_off))
        t_item = np.asarray(split.cand_item).astype(np.int64)
        pos = np.minimum(np.searchsorted(keys, t_item), len(keys) - 1)
        hit = (keys[pos] == t_item) & (t_item > 0)
        shown += np.bincount(pos[hit], minlength=len(keys))
        y = np.asarray(split.cand_target)[hit] > 0
        p, f = pos[hit][y], t_feed[hit][y]
        u = unit(np.asarray(split.user_emb)[f])
        order = np.argsort(p, kind="stable")
        p, u = p[order], u[order]
        if len(p):
            starts = np.r_[0, np.flatnonzero(np.diff(p)) + 1]
            sums[p[starts]] += np.add.reduceat(u, starts, axis=0)
            counts += np.bincount(p, minlength=len(keys))
        print(f"{split.path.name}: candidate rows on val items {int(hit.sum())}, contacts {int(y.sum())}, {(time.time() - started) / 60:.1f} min", flush=True)
    cp = np.minimum(np.searchsorted(keys, item), len(keys) - 1)
    known = (keys[cp] == item) & (item > 0)
    n = np.where(known, counts[cp], 0)
    s = np.where(known, shown[cp], 0)
    score = (unit(sums[cp]) * users[feed]).sum(1).astype(np.float64)
    a_keys, a_vec = np.load(f"{aud_dir}/items.npy"), np.load(f"{aud_dir}/vectors.npy", mmap_mode="r")
    a_pos = np.minimum(np.searchsorted(a_keys, item), len(a_keys) - 1)
    a_ok = (a_keys[a_pos] == item) & (item > 0)
    aud = np.full(len(item), np.nan)
    rows = np.flatnonzero(a_ok)
    for a in range(0, len(rows), 1_000_000):
        part = rows[a:a + 1_000_000]
        aud[part] = (unit(np.asarray(a_vec[a_pos[part]])) * users[feed[part]]).sum(1)
    print(f"val candidates {len(item)}: shown in train feeds {np.mean(s > 0):.4f}, contacted in train feeds {np.mean(n > 0):.4f} "
          f"(positives among them {target[n > 0].sum() / max(target.sum(), 1):.4f})", flush=True)
    for lo in (1, 2, 5):
        m = n >= lo
        auc, pairs = within_feed_auc(score, target, feed, m)
        both = m & a_ok
        auc_c, _ = within_feed_auc(score, target, feed, both)
        auc_a, pairs_b = within_feed_auc(aud, target, feed, both)
        print(f"contacters >= {lo}: candidates {m.mean():.4f}, AUC contact-audience {auc:.4f} ({pairs} pairs); "
              f"on rows with a history audience too ({both.mean():.4f}): contact {auc_c:.4f} vs history audience {auc_a:.4f} ({pairs_b} pairs)", flush=True)
    # contact rate in train feeds as a plain popularity-of-contact signal on the same rows
    ctr = np.where(s > 0, n / np.maximum(s, 1), np.nan)
    m = s >= 5
    auc, pairs = within_feed_auc(np.nan_to_num(ctr), target, feed, m)
    print(f"train contact rate (shown >= 5): candidates {m.mean():.4f}, AUC {auc:.4f} ({pairs} pairs)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
