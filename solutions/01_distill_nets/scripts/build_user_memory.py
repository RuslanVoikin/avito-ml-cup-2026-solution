"""User memory from earlier labelled feeds: what the SAME user was shown in train and contacted / skipped.

    python -I scripts/build_user_memory.py --source data/compact/train_000_063 ... --target data/compact/val \
        --target data/compact/test --out data/features

The history (≤ 256 events) holds the user's own actions only; their past train feeds also hold the items they were
shown and skipped (≈ 76 of 78 per feed) and their contacts per category. Per target candidate (named users only):
  umem_feeds     earlier labelled feeds of the user (0 = not covered; the other columns are NaN then)
  umem_pos_max   max cosine to the user's past contacted candidates (NaN if none)
  umem_neg_max   max cosine to the user's past skipped candidates
  umem_neg_top5  mean of the 5 largest cosines to skipped candidates
  umem_cat_rate  the user's smoothed contact rate in the candidate's category: (pos + 2 · p0) / (shown + 2)
  umem_seen      the same item was shown to the user before (1), contacted then (2), else 0
Writes <out>/<target>_umem.parquet aligned with the target's candidate rows.
"""
import json
import time
from pathlib import Path

import click
import numpy as np
import polars as pl

from avito.io import Split

PRIOR = 2.0


def unit_vectors(split: Split, rows: np.ndarray) -> np.ndarray:
    """Unit float16 vectors of candidate rows (zero where the row has no embedding)."""
    idx = np.asarray(split.cand_emb)[rows]
    ok = idx >= 0
    out = np.zeros((len(rows), 128), dtype=np.float16)
    if ok.any():
        e = np.asarray(split.emb)[idx[ok]].astype(np.float32) * np.asarray(split.emb_inv_norm)[idx[ok]][:, None]
        out[ok] = e.astype(np.float16)
    return out


@click.command()
@click.option("--source", "sources", multiple=True, required=True, type=click.Path(path_type=Path, exists=True))
@click.option("--target", "targets", multiple=True, required=True, type=click.Path(path_type=Path, exists=True))
@click.option("--out", type=click.Path(path_type=Path), required=True)
def main(sources, targets, out: Path):
    started = time.time()
    out.mkdir(parents=True, exist_ok=True)
    tsplits = [Split(t) for t in targets]
    want = np.unique(np.concatenate([np.asarray(s.user_id) for s in tsplits]))
    want = want[want > 0]
    users, vecs, cats, items, labels = [], [], [], [], []
    for path in sources:  # collect every candidate shown to a target user in the source feeds
        src = Split(path)
        fu = np.asarray(src.user_id)
        off = np.asarray(src.cand_off)
        keep = np.flatnonzero(np.isin(fu, want))
        if len(keep) == 0:
            continue
        counts = (off[keep + 1] - off[keep]).astype(np.int64)
        rows = np.concatenate([np.arange(off[f], off[f + 1]) for f in keep])
        users.append(np.repeat(fu[keep], counts))
        vecs.append(unit_vectors(src, rows))
        cats.append(np.asarray(src.cand_cat)[rows].astype(np.int16))
        items.append(np.asarray(src.cand_item)[rows])
        labels.append(np.asarray(src.cand_target)[rows].astype(np.int8))
        print(json.dumps({"source": path.name, "feeds": int(len(keep)), "rows": int(len(rows)),
                          "minutes": round((time.time() - started) / 60, 1)}), flush=True)
    u = np.concatenate(users); v = np.concatenate(vecs); c = np.concatenate(cats); it = np.concatenate(items)
    y = np.concatenate(labels)
    order = np.argsort(u, kind="stable")
    u, v, c, it, y = u[order], v[order], c[order], it[order], y[order]
    starts = np.searchsorted(u, want, side="left"); ends = np.searchsorted(u, want, side="right")
    span = {int(w): (int(a), int(b)) for w, a, b in zip(want, starts, ends) if b > a}
    p0 = float(y.mean())
    feed_counts = {}  # earlier feeds per user = distinct (user) blocks counted via positives of feed structure
    for path in sources:
        fu = np.asarray(Split(path).user_id)
        for w, n in zip(*np.unique(fu[np.isin(fu, want)], return_counts=True)):
            feed_counts[int(w)] = feed_counts.get(int(w), 0) + int(n)

    for tsplit, tpath in zip(tsplits, targets):
        off = np.asarray(tsplit.cand_off)
        n = int(off[-1])
        cols = {name: np.full(n, np.nan, dtype=np.float32) for name in
                ["umem_pos_max", "umem_neg_max", "umem_neg_top5", "umem_cat_rate"]}
        nfeeds = np.zeros(n, dtype=np.float32)
        seen = np.zeros(n, dtype=np.int8)
        tcat = np.asarray(tsplit.cand_cat).astype(np.int64)
        titem = np.asarray(tsplit.cand_item)
        tusers = np.asarray(tsplit.user_id)
        covered = 0
        for f in range(len(off) - 1):
            w = int(tusers[f])
            if w <= 0 or w not in span:
                continue
            a, b = span[w]
            covered += 1
            lo, hi = off[f], off[f + 1]
            cv = unit_vectors(tsplit, np.arange(lo, hi)).astype(np.float32)
            pv, pc, pit, py = v[a:b].astype(np.float32), c[a:b], it[a:b], y[a:b]
            pos, neg = py > 0, py <= 0
            nfeeds[lo:hi] = feed_counts.get(w, 0)
            if pos.any():
                cols["umem_pos_max"][lo:hi] = (cv @ pv[pos].T).max(1)
            if neg.any():
                s = cv @ pv[neg].T
                cols["umem_neg_max"][lo:hi] = s.max(1)
                k = min(5, s.shape[1])
                cols["umem_neg_top5"][lo:hi] = np.sort(s, axis=1)[:, -k:].mean(1)
            shown = np.bincount(pc.astype(np.int64), minlength=128)
            hit = np.bincount(pc.astype(np.int64), weights=py.astype(np.float64), minlength=128)
            cc = tcat[lo:hi]
            cols["umem_cat_rate"][lo:hi] = ((hit[cc] + PRIOR * p0) / (shown[cc] + PRIOR)).astype(np.float32)
            past = dict(zip(pit.tolist(), py.tolist()))
            seen[lo:hi] = [0 if x not in past else (2 if past[x] > 0 else 1) for x in titem[lo:hi].tolist()]
        frame = pl.DataFrame({**cols, "umem_feeds": nfeeds, "umem_seen": seen})
        frame.write_parquet(out / f"{tpath.name}_umem.parquet")
        print(json.dumps({"target": tpath.name, "feeds": int(len(off) - 1), "covered_feeds": covered,
                          "covered_share": round(covered / (len(off) - 1), 4), "seen_rows": int((seen > 0).sum()),
                          "minutes": round((time.time() - started) / 60, 1)}), flush=True)


if __name__ == "__main__":
    main()
