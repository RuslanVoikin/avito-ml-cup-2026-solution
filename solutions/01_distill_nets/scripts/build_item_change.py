"""Listing-change features: compare each val / test candidate's embedding with the latest EARLIER snapshot of the same
item (its appearance as a candidate or history event in train, and for test also in val).

    python -I scripts/build_item_change.py --reference data/compact/train_000_063 ... --target val --target test

Each split has its own embedding table and listings get re-embedded when they change (24% of the items shown in both
val and test have a different vector). On val, items edited since train16 get more contacts (2.10% vs 1.73%) and
0.03 · z(1 − cos) on top of blend-09 gives +0.0007 / +0.0006 on val_a / val_b.

Output: data/features/<target>_chg.parquet, row-aligned with the target's candidates: chg_seen (an earlier snapshot
exists), chg_dist (1 − cosine to the latest earlier snapshot, 0 if none), chg_days (days since it, −1 if none).
Only past snapshots are used: train for val; train and val for test.
"""

from pathlib import Path

import click
import numpy as np
import polars as pl

from avito.io import Split


def latest_snapshots(split: Split, wanted: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For the items of `wanted` (sorted unique ids) seen in `split` (as candidates or history events): the
    position in `wanted`, the latest feed timestamp and that row's embedding vector (int8)."""
    ts_feed = np.asarray(split.timestamp).astype(np.int64)
    found_pos, found_ts, found_vec = [], [], []
    for prefix, off_name in (("cand", "cand_off"), ("hist", "hist_off")):
        off = np.asarray(getattr(split, off_name))
        item = np.asarray(getattr(split, f"{prefix}_item")).astype(np.int64)
        emb_idx = np.asarray(getattr(split, f"{prefix}_emb")).astype(np.int64)
        at = np.searchsorted(wanted, item).clip(0, len(wanted) - 1)
        keep = np.flatnonzero((wanted[at] == item) & (emb_idx >= 0))
        if not len(keep):
            continue
        feed = np.searchsorted(off, keep, side="right") - 1
        pos, ts = at[keep], ts_feed[feed]
        order = np.lexsort((ts, pos))  # last row per item = latest
        last = order[np.r_[pos[order][1:] != pos[order][:-1], True]]
        found_pos.append(pos[last]); found_ts.append(ts[last])
        found_vec.append(np.asarray(split.emb[emb_idx[keep][last]]))
    if not found_pos:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros((0, 128), np.int8)
    pos, ts, vec = np.concatenate(found_pos), np.concatenate(found_ts), np.concatenate(found_vec)
    order = np.lexsort((ts, pos))
    last = order[np.r_[pos[order][1:] != pos[order][:-1], True]]
    return pos[last], ts[last], vec[last]


def update(best_ts, best_vec, pos, ts, vec):
    newer = ts > best_ts[pos]
    best_ts[pos[newer]] = ts[newer]
    best_vec[pos[newer]] = vec[newer]


@click.command()
@click.option("--reference", "reference_paths", multiple=True, required=True, type=click.Path(path_type=Path, exists=True),
              help="train chunks (earlier than val and test)")
@click.option("--val", "val_path", default="data/compact/val", show_default=True, type=click.Path(path_type=Path))
@click.option("--test", "test_path", default="data/compact/test", show_default=True, type=click.Path(path_type=Path))
@click.option("--features-dir", default="data/features", show_default=True, type=click.Path(path_type=Path))
def main(reference_paths, val_path: Path, test_path: Path, features_dir: Path):
    features_dir.mkdir(parents=True, exist_ok=True)
    val, test = Split(val_path), Split(test_path)
    wanted = np.unique(np.concatenate([np.asarray(val.cand_item), np.asarray(test.cand_item)]).astype(np.int64))
    best_ts = np.full(len(wanted), -1, np.int64)
    best_vec = np.zeros((len(wanted), 128), np.int8)
    for path in reference_paths:
        update(best_ts, best_vec, *latest_snapshots(Split(path), wanted))
        print(f"{path}: items with a train snapshot so far {(best_ts >= 0).mean() * 100:.1f}%", flush=True)
    for name, split, extra in (("val", val, None), ("test", test, val)):
        ts_ref, vec_ref = best_ts.copy(), best_vec.copy()
        if extra is not None:  # test: val is an earlier snapshot as well
            update(ts_ref, vec_ref, *latest_snapshots(extra, wanted))
        off = np.asarray(split.cand_off)
        feed_ts = np.repeat(np.asarray(split.timestamp).astype(np.int64), np.diff(off))
        item = np.asarray(split.cand_item).astype(np.int64)
        emb_idx = np.asarray(split.cand_emb).astype(np.int64)
        at = np.searchsorted(wanted, item)
        ref_ts = ts_ref[at]
        seen = (ref_ts >= 0) & (ref_ts < feed_ts) & (emb_idx >= 0)
        now = np.asarray(split.emb[np.where(seen, emb_idx, 0)], dtype=np.float32)
        old = vec_ref[at].astype(np.float32)
        cos = (now * old).sum(1) / np.maximum(np.linalg.norm(now, axis=1) * np.linalg.norm(old, axis=1), 1e-6)
        dist = np.where(seen, np.clip(1 - cos, 0, None), 0).astype(np.float32)
        days = np.where(seen, (feed_ts - ref_ts) / 86400, -1).astype(np.float32)
        target = features_dir / f"{split.path.name}_chg.parquet"
        pl.DataFrame({"chg_seen": seen.astype(np.float32), "chg_dist": dist, "chg_days": days}).write_parquet(target)
        print(f"{target}: seen {seen.mean() * 100:.1f}%, changed {(dist > 1e-6).mean() * 100:.1f}%", flush=True)


if __name__ == "__main__":
    main()
