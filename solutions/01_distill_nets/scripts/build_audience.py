"""Audience vectors: an item's mean (unit) user embedding over the users whose history holds it — the item placed in the
user-tower space by who actually interacted with it (a collaborative view next to the content vector and item2vec).
On val (local data, audiences of median 2) the cosine to the current user already ranks covered candidates at AUC 0.589.

Corpus as scripts/build_item2vec.py: the latest feed per user and split (anonymous feeds each once); every history event
adds the feed's unit user embedding to its item. Items with >= --min-count events are kept. Writes <out>/items.npy
(sorted ids) + <out>/vectors.npy (float16 unit rows, 128-d) — the format of the item2vec model dir, so
scripts/build_i2v_tables.py turns it into --i2v-dir tables.

    python -I scripts/build_audience.py --split data/compact/train_000_063 ... --split data/compact/test --out runs/aud_model
"""
import json
import time
from pathlib import Path

import click
import numpy as np

from avito.io import Split


def latest_feed_per_user(split: Split, earliest: bool = False) -> np.ndarray:
    user, ts = np.asarray(split.user_id), np.asarray(split.timestamp)
    order = np.lexsort((ts, user))
    if earliest:  # the first feed of each user instead: its history holds none of the user's later contacts
        last = np.r_[True, user[order][1:] != user[order][:-1]]
    else:
        last = np.r_[user[order][1:] != user[order][:-1], True]
    keep = np.zeros(len(user), dtype=bool)
    keep[order[last]] = True
    keep |= user == 0
    return np.flatnonzero(keep)


@click.command()
@click.option("--split", "splits", multiple=True, required=True, type=click.Path(path_type=Path, exists=True))
@click.option("--out", type=click.Path(path_type=Path), required=True)
@click.option("--min-count", default=5, show_default=True)
@click.option("--chunk", default=20_000_000, show_default=True, help="events per accumulation chunk")
@click.option("--shrink", default=0.0, show_default=True,
              help="> 0: vector = unit mean * n / (n + shrink) (a small audience gives a short vector; 0 = unit vectors)")
@click.option("--count-col", is_flag=True, help="append log1p(audience size) / 7 as one more column (confidence)")
@click.option("--earliest", is_flag=True, help="corpus = the EARLIEST feed per user and split (no own later contacts)")
@click.option("--max-count", default=0, show_default=True,
              help="> 0: keep only items with at most this many events (e.g. min 1 / max 4 = a small-audience view that "
                   "complements a min-count-5 table, read side by side through a comma list of --i2v-dir tables)")
@click.option("--drop-shown", is_flag=True,
              help="drop every history event of a user on an item that was a CANDIDATE in any feed of that user (in the "
                   "given splits): the user's later interactions with items shown to them carry their own labels, which "
                   "leaks into small audiences of TRAIN feeds (val AUC 0.58 vs train 0.65 for 1-4 users, 2026-11-13)")
@click.option("--cand-vocab", is_flag=True, help="keep only items that are a candidate in some given split (a view for "
              "candidates only, e.g. small audiences: most rare items are never a candidate)")
def main(splits, out, min_count, chunk, shrink, count_col, earliest, max_count, drop_shown, cand_vocab):
    started = time.time()
    out.mkdir(parents=True, exist_ok=False)
    items_all, users_all = [], []  # per event: item id, (split index, feed index)
    uvecs, uids_all, shown_all = [], [], []  # drop_shown: per event user id; per candidate row (user id << 32 | item)
    cand_items = []  # cand_vocab: unique candidate items per split
    for si, path in enumerate(splits):
        split = Split(path)
        off = np.asarray(split.hist_off); h_item = np.asarray(split.hist_item).astype(np.int64)
        feeds = latest_feed_per_user(split, earliest)
        ln = off[feeds + 1] - off[feeds]
        seg = np.repeat(np.arange(len(feeds)), ln)
        idx = off[feeds][seg] + (np.arange(int(ln.sum())) - np.repeat(np.cumsum(ln) - ln, ln))
        items_all.append(h_item[idx])
        u = np.asarray(split.user_emb, dtype=np.float32)[feeds]
        u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-6)
        base = sum(len(v) for v in uvecs)
        users_all.append((base + seg).astype(np.int64))
        uvecs.append(u.astype(np.float16))
        if drop_shown:
            user_id = np.asarray(split.user_id).astype(np.int64)
            uids_all.append(user_id[feeds][seg])
            c_off = np.asarray(split.cand_off)
            c_user = np.repeat(user_id, np.diff(c_off))
            named = c_user != 0
            shown_all.append(np.unique((c_user[named] << 32) | np.asarray(split.cand_item).astype(np.int64)[named]))
        if cand_vocab:
            cand_items.append(np.unique(np.asarray(split.cand_item).astype(np.int64)))
        print(json.dumps({"split": path.name, "feeds": int(len(feeds)), "events": int(ln.sum())}), flush=True)
    items = np.concatenate(items_all); users = np.concatenate(users_all); U = np.concatenate(uvecs)
    del items_all, users_all, uvecs
    keep = items > 0
    if drop_shown:
        uids = np.concatenate(uids_all); del uids_all
        shown = np.unique(np.concatenate(shown_all)); del shown_all
        key = (uids << 32) | items
        at = np.minimum(np.searchsorted(shown, key), len(shown) - 1)
        leak = (uids != 0) & (shown[at] == key)
        print(json.dumps({"shown_pairs": int(len(shown)), "dropped_events": int((leak & keep).sum()), "share": round(float((leak & keep).sum() / max(keep.sum(), 1)), 4)}), flush=True)
        keep &= ~leak
        del uids, shown, key, at, leak
    items, users = items[keep], users[keep]
    ids, counts = np.unique(items, return_counts=True)
    in_vocab = (counts >= min_count) & ((counts <= max_count) if max_count > 0 else True)
    if cand_vocab:
        cands = np.unique(np.concatenate(cand_items)); del cand_items
        at = np.minimum(np.searchsorted(cands, ids), len(cands) - 1)
        in_vocab &= cands[at] == ids
    vocab = ids[in_vocab]
    pos = np.searchsorted(vocab, items)
    ok = (pos < len(vocab)) & (vocab[np.minimum(pos, len(vocab) - 1)] == items)
    pos, users = pos[ok], users[ok]
    print(json.dumps({"events": int(len(pos)), "vocabulary": int(len(vocab)), "minutes": round((time.time() - started) / 60, 1)}), flush=True)
    sums = np.zeros((len(vocab), U.shape[1]), dtype=np.float32)
    order = np.argsort(pos, kind="stable"); pos, users = pos[order], users[order]
    for a in range(0, len(pos), chunk):
        p, u = pos[a:a + chunk], users[a:a + chunk]
        starts = np.r_[0, np.flatnonzero(np.diff(p)) + 1]
        sums[p[starts]] += np.add.reduceat(U[u].astype(np.float32), starts, axis=0)
    sums /= np.maximum(np.linalg.norm(sums, axis=1, keepdims=True), 1e-6)
    sizes = counts[in_vocab].astype(np.float32)  # audience size (events) of every vocabulary item
    if shrink > 0:
        sums *= (sizes / (sizes + shrink))[:, None]
    if count_col:
        sums = np.concatenate([sums, (np.log1p(sizes) / 7.0)[:, None]], axis=1)
    np.save(out / "items.npy", vocab.astype(np.int64))
    np.save(out / "vectors.npy", sums.astype(np.float16))
    (out / "run.json").write_text(json.dumps({"splits": [str(s) for s in splits], "min_count": min_count, "shrink": shrink, "count_col": count_col, "earliest": earliest, "max_count": max_count, "drop_shown": drop_shown, "cand_vocab": cand_vocab, "vocabulary": int(len(vocab)),
                                              "dim": int(sums.shape[1])}, indent=2) + "\n")
    print(json.dumps({"done": True, "minutes": round((time.time() - started) / 60, 1)}), flush=True)


if __name__ == "__main__":
    main()
