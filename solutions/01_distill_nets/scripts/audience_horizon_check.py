"""Does an audience view see the future of val candidates? The full-corpus audience vectors (scripts/build_audience.py over
train + val + test histories) place a val candidate by users whose LATER (test-period) histories hold it; test candidates
get only a 0-3 day look-ahead. This compares the within-feed AUC of cos(user, audience(candidate)) on the val candidates
covered by EVERY given audience model (same rows for all), e.g. full corpus vs train + val vs train only. Equal AUCs ->
the view carries no look-ahead; a drop from full to train + val -> the test period enriches val vectors.

    python -I scripts/audience_horizon_check.py data/compact/val runs/aud_model runs/aud_model_trval runs/aud_model_past
"""
import sys

import numpy as np

from avito.io import Split


def within_feed_auc(score: np.ndarray, target: np.ndarray, feed: np.ndarray, mask: np.ndarray) -> tuple[float, int]:
    """Pooled pairwise AUC over (positive, negative) pairs of the same feed among masked rows; also the number of feeds."""
    f, s, y = feed[mask], score[mask], target[mask].astype(np.int64)
    order = np.lexsort((s, f))
    f, y = f[order], y[order]
    start = np.r_[0, np.flatnonzero(np.diff(f)) + 1]
    grp = np.repeat(np.arange(len(start)), np.diff(np.r_[start, len(f)]))
    rank = np.arange(len(f)) - start[grp] + 1
    n_pos = np.bincount(grp, y)
    n_neg = np.bincount(grp) - n_pos
    above = np.bincount(grp, rank * y) - n_pos * (n_pos + 1) / 2  # negatives ranked below each positive
    pairs = n_pos * n_neg
    used = pairs > 0
    return float(above[used].sum() / pairs[used].sum()), int(used.sum())


def main(split_path: str, models: list[str]) -> None:
    split = Split(split_path)
    off = np.asarray(split.cand_off)
    item = np.asarray(split.cand_item).astype(np.int64)
    target = np.asarray(split.cand_target)
    counts = np.diff(off)
    feed = np.repeat(np.arange(len(counts)), counts)
    users = np.asarray(split.user_emb, dtype=np.float32)
    users /= np.maximum(np.linalg.norm(users, axis=1, keepdims=True), 1e-6)
    found, covered_by_all = [], np.ones(len(item), bool)
    for model in models:
        keys = np.load(f"{model}/items.npy")
        vectors = np.load(f"{model}/vectors.npy", mmap_mode="r")
        pos = np.minimum(np.searchsorted(keys, item), len(keys) - 1)
        has = keys[pos] == item
        found.append((pos, has, vectors))
        covered_by_all &= has
    print(f"val candidates {len(item)}, covered by every model {covered_by_all.mean():.4f}", flush=True)
    rows = np.flatnonzero(covered_by_all)
    for model, (pos, has, vectors) in zip(models, found):
        score = np.full(len(item), np.nan, dtype=np.float64)
        for a in range(0, len(rows), 1_000_000):
            part = rows[a:a + 1_000_000]
            vec = np.asarray(vectors[pos[part]], dtype=np.float32)[:, :users.shape[1]]  # a --count-col model has one more column
            score[part] = (vec * users[feed[part]]).sum(1) / np.maximum(np.linalg.norm(vec, axis=1), 1e-6)
        auc_all, feeds_all = within_feed_auc(score, target, feed, covered_by_all)
        own = has.copy()
        own_score = np.full(len(item), np.nan, dtype=np.float64)
        own_rows = np.flatnonzero(own)
        for a in range(0, len(own_rows), 1_000_000):
            part = own_rows[a:a + 1_000_000]
            vec = np.asarray(vectors[pos[part]], dtype=np.float32)[:, :users.shape[1]]
            own_score[part] = (vec * users[feed[part]]).sum(1) / np.maximum(np.linalg.norm(vec, axis=1), 1e-6)
        auc_own, feeds_own = within_feed_auc(own_score, target, feed, own)
        print(f"{model}: own coverage {has.mean():.4f}, AUC on rows covered by all {auc_all:.4f} ({feeds_all} feeds), "
              f"AUC on own rows {auc_own:.4f} ({feeds_own} feeds)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
