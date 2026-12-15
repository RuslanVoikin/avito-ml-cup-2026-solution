"""Future popularity of each val / test candidate (the `fp` post term of jobs/local/post16.py).

For a candidate (item, feed with timestamp t) the feature is the number of DISTINCT LATER FEEDS whose history holds at
least one type-1 event (view) of the same item:

    val   later feeds = val and test feeds with  t < timestamp <= t + 3 days   -> val_future_type1_3d.npy
    test  later feeds = test feeds with          t < timestamp (to the end of the test period) -> test_future_type1.npy

Exact rule (recovered on 2026-11-19 from the two cached files; the original builders fp_post.py / future_pop2.py are lost):
  * history events carry no time of their own, so an event is dated by the timestamp of the feed that holds it;
  * a feed counts once per item, however many type-1 events of the item its history has (dedup by (feed, item));
  * every later feed counts, including a later feed of the same user (the feature is NOT restricted to other users);
  * the lower bound is strict (feeds with the same timestamp do not count), the upper bound of the val window is inclusive;
  * val uses the histories of val AND test feeds (late val rows reach into the test period); test uses test feeds only.
Output: int64, one value per candidate row, row-aligned with data/compact/<split>/cand_item.npy.

    python -I scripts/build_future_pop.py --out data/features_fp_rebuilt --check data/features_fp

`--check DIR` compares the rebuilt arrays with DIR's files (dtype, shape, every value) and, if `--out` was written, the
md5 of the saved files. Verified 2026-11-19: both files identical, 0 of 1,389,971 val rows and 0 of 2,904,806 test rows
differ, file md5 equal. (Rules that do NOT reproduce the files: counting events instead of feeds - 1,361 val rows differ;
excluding the row's own user - 59 / 170 rows differ; val histories only - 35,536 rows differ.)
"""
import hashlib
from pathlib import Path

import click
import numpy as np

from avito.io import Split

TIME_BITS = 33            # timestamps fit in 33 bits
ITEM_BITS = 28            # item ids fit in 28 bits (max id 111,319,557)
VIEW_TYPE = 1
VAL_WINDOW_SECONDS = 3 * 86400
FILES = {"val": "val_future_type1_3d.npy", "test": "test_future_type1.npy"}


def view_pairs(split: Split, feed_mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(item, feed timestamp) of every distinct (feed, item) pair with a type-1 history event.
    feed_mask (bool per feed, optional): only these feeds' histories count - e.g. the randomized pool of a train chunk."""
    hist_off = np.asarray(split.hist_off)
    hist_feed = np.repeat(np.arange(len(hist_off) - 1, dtype=np.int64), np.diff(hist_off))
    is_view = np.asarray(split.hist_etype) == VIEW_TYPE
    if feed_mask is not None:
        is_view = is_view & np.asarray(feed_mask, bool)[hist_feed]
    view_item = np.asarray(split.hist_item).astype(np.int64)[is_view]
    assert view_item.size == 0 or (view_item.min() >= 0 and view_item.max() < (1 << ITEM_BITS)), "item id out of range"
    pair = np.unique((hist_feed[is_view] << ITEM_BITS) | view_item)
    pair_feed, pair_item = pair >> ITEM_BITS, pair & ((1 << ITEM_BITS) - 1)
    return pair_item, np.asarray(split.timestamp).astype(np.int64)[pair_feed]


def later_feed_counts(split: Split, pools: list[tuple[np.ndarray, np.ndarray]], window: int | None,
                      end_time: np.ndarray | None = None) -> np.ndarray:
    """Per candidate row: number of pool pairs with the row's item and a feed timestamp in (t, t + window] (None = no end).
    end_time (int64 per FEED, optional): an absolute, inclusive upper bound instead of the window - e.g. the end of the
    feed's 4-day block when the feature is built test-faithfully for train feeds (not used for val / test)."""
    cand_off = np.asarray(split.cand_off)
    item = np.asarray(split.cand_item).astype(np.int64)
    row_time = np.repeat(np.asarray(split.timestamp).astype(np.int64), np.diff(cand_off))
    assert row_time.max() < (1 << TIME_BITS) - (window or 0) and item.max() < (1 << ITEM_BITS)
    pool_item = np.concatenate([p[0] for p in pools])
    pool_time = np.concatenate([p[1] for p in pools])
    keys = np.sort((pool_item << TIME_BITS) | pool_time)
    row_key = (item << TIME_BITS) | row_time
    first_later = np.searchsorted(keys, row_key, side="right")
    if end_time is not None:
        row_end = np.repeat(np.asarray(end_time).astype(np.int64), np.diff(cand_off))
        end = np.searchsorted(keys, (item << TIME_BITS) | np.maximum(row_end, row_time), side="right")
    elif window is None:
        end = np.searchsorted(keys, (item + 1) << TIME_BITS, side="left")
    else:
        end = np.searchsorted(keys, row_key + window, side="right")
    return (end - first_later).astype(np.int64)


def md5_of(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


@click.command()
@click.option("--val", "val_path", default="data/compact/val", show_default=True, type=click.Path(path_type=Path, exists=True))
@click.option("--test", "test_path", default="data/compact/test", show_default=True, type=click.Path(path_type=Path, exists=True))
@click.option("--out", type=click.Path(path_type=Path), default=None, help="directory for the two .npy files (existing files are never overwritten)")
@click.option("--check", type=click.Path(path_type=Path, exists=True), default=None, help="directory with reference files to compare with")
def main(val_path: Path, test_path: Path, out: Path | None, check: Path | None):
    val, test = Split(val_path), Split(test_path)
    val_pairs, test_pairs = view_pairs(val), view_pairs(test)
    built = {"val": later_feed_counts(val, [val_pairs, test_pairs], VAL_WINDOW_SECONDS),
             "test": later_feed_counts(test, [test_pairs], None)}
    for name, values in built.items():
        print(f"{name}: rows {len(values)}, rows > 0 {int((values > 0).sum())} ({(values > 0).mean():.4f}), max {int(values.max())}, sum {int(values.sum())}")
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        for name, values in built.items():
            target = out / FILES[name]
            if target.exists():
                raise click.ClickException(f"{target} exists - not overwritten (choose another --out)")
            np.save(target, values)
            print(f"wrote {target} md5 {md5_of(target)}")
    if check is not None:
        all_equal = True
        for name, values in built.items():
            reference_path = check / FILES[name]
            reference = np.load(reference_path)
            same = reference.dtype == values.dtype and reference.shape == values.shape and bool(np.array_equal(reference, values))
            differing = int((reference != values).sum()) if reference.shape == values.shape else -1
            line = f"check {name}: dtype {reference.dtype} / {values.dtype}, shape {reference.shape} / {values.shape}, differing rows {differing} -> {'IDENTICAL' if same else 'DIFFERENT'}"
            if out is not None:
                line += f"; file md5 {md5_of(reference_path)} / {md5_of(out / FILES[name])}"
                same = same and md5_of(reference_path) == md5_of(out / FILES[name])
            print(line)
            all_equal = all_equal and same
        if not all_equal:
            raise click.ClickException("rebuilt feature differs from the reference")
        print("OK: the rebuilt feature reproduces the reference bit for bit")


if __name__ == "__main__":
    main()
