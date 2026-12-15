"""Behavioural item embeddings (item2vec: skip-gram over user histories) as a signal next to the content vectors.

    python -I scripts/build_item2vec.py --split data/compact/train_000_063 ... --split data/compact/val \
        --split data/compact/test --out data/item2vec

One history per user and split (the user's latest feed; anonymous feeds each count once) in chronological order
forms the corpus (test-wide aggregates are allowed, so val / test histories join train's). Writes
<out>/vectors.npy (float16, unit rows) + <out>/items.npy (sorted item ids) for every kept item, then per split
<out>/<split>_i2v.parquet with, per candidate, the max / mean / recency-weighted cosine to the feed's history
items and the share of history items with a vector (NaN where the candidate has none).
"""

import json
import time
from pathlib import Path

import click
import numpy as np
import polars as pl
from gensim.models import Word2Vec

from avito.io import Split


def latest_feed_per_user(split: Split) -> np.ndarray:
    """Feed indices: the latest feed of every named user plus every anonymous feed."""
    user, ts = np.asarray(split.user_id), np.asarray(split.timestamp)
    order = np.lexsort((ts, user))
    last = np.r_[user[order][1:] != user[order][:-1], True]
    keep = np.zeros(len(user), dtype=bool)
    keep[order[last]] = True
    keep |= user == 0
    return np.flatnonzero(keep)


@click.command()
@click.option("--split", "splits", multiple=True, required=True, type=click.Path(path_type=Path, exists=True))
@click.option("--score", "score_splits", multiple=True, type=click.Path(path_type=Path, exists=True),
              help="splits to write candidate features for (default: the non-train --split ones)")
@click.option("--dim", default=64, show_default=True)
@click.option("--window", default=5, show_default=True)
@click.option("--min-count", default=5, show_default=True)
@click.option("--epochs", default=3, show_default=True)
@click.option("--workers", default=12, show_default=True)
@click.option("--skip-types", default="", show_default=True,
              help="comma list of history event types left out of the corpus, e.g. 1 = views (co-engagement vectors)")
@click.option("--out", type=click.Path(path_type=Path), required=True)
@click.option("--drop-shown", is_flag=True,
              help="drop every history event of a named user on an item that was a candidate in any of that user's feeds "
                   "(their own labels sit in their later histories; same fix as scripts/build_audience.py --drop-shown)")
def main(splits, score_splits, dim, window, min_count, epochs, workers, skip_types, out: Path, drop_shown: bool = False):
    skip = np.array([int(t) for t in skip_types.split(",") if t.strip()], dtype=np.int64)
    started = time.time()
    out.mkdir(parents=True, exist_ok=True)
    corpus = out / "corpus.txt"
    tokens = 0
    shown = None  # drop_shown: sorted (user id << 32 | item) of every candidate row of a named user
    if drop_shown:
        parts = []
        for path in splits:
            s = Split(path)
            c_user = np.repeat(np.asarray(s.user_id).astype(np.int64), np.diff(np.asarray(s.cand_off)))
            named = c_user != 0
            parts.append(np.unique((c_user[named] << 32) | np.asarray(s.cand_item).astype(np.int64)[named]))
        shown = np.unique(np.concatenate(parts))
        del parts
    with corpus.open("w") as handle:
        for path in splits:
            split = Split(path)
            off, items = np.asarray(split.hist_off), np.asarray(split.hist_item)
            uid = np.asarray(split.user_id).astype(np.int64) if shown is not None else None
            etypes = np.asarray(split.hist_etype) if len(skip) else None
            for feed in latest_feed_per_user(split):
                seq = items[off[feed]:off[feed + 1]][::-1]  # newest first in the data -> chronological
                if len(skip):
                    seq = seq[~np.isin(etypes[off[feed]:off[feed + 1]][::-1], skip)]
                if shown is not None and uid[feed] != 0:
                    k = (uid[feed] << 32) | seq.astype(np.int64)
                    seq = seq[shown[np.minimum(np.searchsorted(shown, k), len(shown) - 1)] != k]
                seq = seq[seq > 0]
                if len(seq) >= 2:
                    handle.write(" ".join(map(str, seq.tolist())) + "\n")
                    tokens += len(seq)
            print(json.dumps({"split": path.name, "tokens_so_far": tokens, "minutes": round((time.time() - started) / 60, 1)}), flush=True)
    model = Word2Vec(corpus_file=str(corpus), vector_size=dim, window=window, min_count=min_count, sg=1, negative=5,
                     sample=1e-4, epochs=epochs, workers=workers, seed=0)
    keys = np.array([int(k) for k in model.wv.index_to_key], dtype=np.int64)
    vectors = model.wv.vectors.astype(np.float32)
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-6)
    order = np.argsort(keys)
    keys, vectors = keys[order], vectors[order]
    np.save(out / "items.npy", keys)
    np.save(out / "vectors.npy", vectors.astype(np.float16))
    corpus.unlink()
    print(json.dumps({"vocabulary": len(keys), "minutes": round((time.time() - started) / 60, 1)}), flush=True)

    def lookup(ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pos = np.clip(np.searchsorted(keys, ids), 0, len(keys) - 1)
        return pos, (keys[pos] == ids) & (ids > 0)

    for path in score_splits or [p for p in splits if not p.name.startswith("train")]:
        split = Split(path)
        c_off, h_off = np.asarray(split.cand_off), np.asarray(split.hist_off)
        c_pos, c_ok = lookup(np.asarray(split.cand_item).astype(np.int64))
        h_pos, h_ok = lookup(np.asarray(split.hist_item).astype(np.int64))
        rows = int(c_off[-1])
        best, mean, recent = (np.full(rows, np.nan, dtype=np.float32) for _ in range(3))
        cover = np.zeros(rows, dtype=np.float32)
        for feed in range(len(c_off) - 1):
            a, b, ha, hb = c_off[feed], c_off[feed + 1], h_off[feed], h_off[feed + 1]
            hk = np.flatnonzero(h_ok[ha:hb])
            cover[a:b] = len(hk) / max(hb - ha, 1)
            ck = np.flatnonzero(c_ok[a:b])
            if len(hk) == 0 or len(ck) == 0:
                continue
            sims = vectors[c_pos[a:b][ck]].astype(np.float32) @ vectors[h_pos[ha:hb][hk]].astype(np.float32).T
            decay = 0.97 ** hk.astype(np.float32)  # history is newest first
            best[a + ck] = sims.max(1)
            mean[a + ck] = sims.mean(1)
            recent[a + ck] = (sims * decay).sum(1) / decay.sum()
        pl.DataFrame({"i2v_max": best, "i2v_mean": mean, "i2v_recent": recent, "i2v_cover": cover}).write_parquet(
            out / f"{path.name}_i2v.parquet")
        print(json.dumps({"split": path.name, "rows": rows, "with_vector": round(float(np.isfinite(best).mean()), 3),
                          "minutes": round((time.time() - started) / 60, 1)}), flush=True)


if __name__ == "__main__":
    main()
