"""Privileged future events of every train feed: what the user did after the feed was shown.

    python -I scripts/build_future.py --train data/compact/train_000_063 ... --out data/future

History events carry no timestamps, so the user's next feed (any chunk, strictly later timestamp) is aligned
with the current one: its history is newest first and should continue with the current feed's history, so the
first index k where the next history matches the current history's newest MATCH events (item and event type)
splits it into k events after the current feed and the old ones. The FUTURE events closest to the current feed
(next history[max(0, k - FUTURE) : k]) are written per chunk, aligned with its feeds, for a privileged teacher
(train-time inputs only; the student never sees them). Events on the feed's own candidates are dropped by
default: right after a feed the user opens the items they contact (84% of positives match a future event, the
first event after the feed is a positive 79% of the time, negatives 0.25%), so they would hand the teacher the
labels instead of the user's later interests:
  fut_off [F + 1] int64, fut_vec [n, 128] int8 (embedding vectors: tables are per chunk), fut_cat / fut_etype /
  fut_esrc [n] int8, fut_item [n] int32, fut_step [n] int16 (0 = first event after the feed), fut_new [F] int32 (k; -1 = no next feed
  or no alignment), fut_gap [F] float32 (hours to the next feed; -1 = none).
"""

import json
import time
from pathlib import Path

import click
import numba
import numpy as np

from avito.io import Split

MATCH = 4  # consecutive events that must agree to accept an alignment


@numba.njit(cache=True)
def align(cur_off, cur_item, cur_type, nxt_off, nxt_item, nxt_type, pairs_cur, pairs_nxt, cap):
    """For each (current feed, next feed) pair: number of next-history events newer than the current feed."""
    out = np.full(len(pairs_cur), -1, dtype=np.int32)
    for p in range(len(pairs_cur)):
        a0, a1 = cur_off[pairs_cur[p]], cur_off[pairs_cur[p] + 1]
        b0, b1 = nxt_off[pairs_nxt[p]], nxt_off[pairs_nxt[p] + 1]
        na, nb = a1 - a0, b1 - b0
        if na == 0:  # no history before the current feed: everything the next feed remembers is newer
            out[p] = nb
            continue
        need = min(MATCH, na)
        for k in range(nb):
            ok = True
            for j in range(need):
                if k + j >= nb or nxt_item[b0 + k + j] != cur_item[a0 + j] or nxt_type[b0 + k + j] != cur_type[a0 + j]:
                    ok = False
                    break
            if ok:
                out[p] = k
                break
        if out[p] < 0 and nb >= cap:  # the current history was pushed out of the capped window: all newer
            out[p] = nb
    return out


@click.command()
@click.option("--train", "train_paths", multiple=True, required=True, type=click.Path(path_type=Path, exists=True))
@click.option("--out", "out_dir", type=click.Path(path_type=Path), required=True)
@click.option("--future", default=32, show_default=True, help="future events kept per feed (closest to the feed)")
@click.option("--cap", default=256, show_default=True, help="history length cap of the data")
@click.option("--keep-candidates/--drop-candidates", default=False, show_default=True,
              help="keep future events on the feed's own candidates (they reveal the labels)")
def main(train_paths, out_dir: Path, future, cap, keep_candidates):
    started = time.time()
    splits = [Split(p) for p in train_paths]
    users = [np.asarray(s.user_id) for s in splits]
    stamps = [np.asarray(s.timestamp) for s in splits]
    chunk = np.concatenate([np.full(len(u), c, dtype=np.int8) for c, u in enumerate(users)])
    local = np.concatenate([np.arange(len(u), dtype=np.int32) for u in users])
    user, stamp = np.concatenate(users), np.concatenate(stamps)
    order = np.lexsort((local, chunk, stamp, user))
    same = (user[order][1:] == user[order][:-1]) & (user[order][1:] != 0) & (stamp[order][1:] > stamp[order][:-1])
    cur, nxt = order[:-1][same], order[1:][same]  # global feed index -> its user's next feed
    print(json.dumps({"feeds": len(user), "with_next_feed": int(len(cur)), "share": round(len(cur) / len(user), 4)}), flush=True)

    hist = [(np.asarray(s.hist_off), np.asarray(s.hist_item), np.asarray(s.hist_etype)) for s in splits]
    new = np.full(len(user), -1, dtype=np.int32)
    gap = np.full(len(user), -1.0, dtype=np.float32)
    gap[cur] = (stamp[nxt] - stamp[cur]) / 3600
    for a in range(len(splits)):  # align pair by pair, grouped by the (current chunk, next chunk) combination
        for b in range(len(splits)):
            m = (chunk[cur] == a) & (chunk[nxt] == b)
            if m.any():
                new[cur[m]] = align(*hist[a], *hist[b], local[cur[m]], local[nxt[m]], cap)
    aligned = new[cur] >= 0
    k = new[cur][aligned]
    print(json.dumps({"aligned": round(float(aligned.mean()), 4), "new_events_p10_50_90": np.percentile(k, [10, 50, 90]).tolist(),
                      "zero_new": round(float((k == 0).mean()), 4), "minutes": round((time.time() - started) / 60, 1)}), flush=True)

    # Future events per current chunk: next-history slots [max(0, k - future), k) of the next feed.
    for a, split in enumerate(splits):
        m = (chunk[cur] == a) & (new[cur] > 0)
        feeds, nexts = local[cur[m]], nxt[m]
        counts = np.zeros(split.n_feeds, dtype=np.int64)
        take = np.minimum(new[cur[m]], future)
        counts[feeds] = take
        off = np.zeros(split.n_feeds + 1, dtype=np.int64)
        np.cumsum(counts, out=off[1:])
        n = int(off[-1])
        vec = np.zeros((n, 128), dtype=np.int8)
        cat, etype, esrc = (np.zeros(n, dtype=np.int8) for _ in range(3))
        item = np.zeros(n, dtype=np.int32)
        step = np.zeros(n, dtype=np.int16)
        for b, nsplit in enumerate(splits):  # gather from the next feed's chunk (its own embedding table)
            mb = chunk[nexts] == b
            if not mb.any():
                continue
            n_off = np.asarray(nsplit.hist_off)
            first = n_off[local[nexts[mb]]]                   # next-history start of each next feed
            kk, tk = new[cur[m]][mb], take[mb]
            slots = np.repeat(first + kk - tk, tk) + (np.arange(tk.sum()) - np.repeat(np.cumsum(tk) - tk, tk))
            dest = np.repeat(off[feeds[mb]], tk) + (np.arange(tk.sum()) - np.repeat(np.cumsum(tk) - tk, tk))
            rows = np.asarray(nsplit.hist_emb)[slots]
            has = rows >= 0
            vec[dest[has]] = np.asarray(nsplit.emb)[rows[has]]
            cat[dest] = np.asarray(nsplit.hist_cat)[slots]
            etype[dest] = np.asarray(nsplit.hist_etype)[slots]
            esrc[dest] = np.asarray(nsplit.hist_esrc)[slots]
            item[dest] = np.asarray(nsplit.hist_item)[slots]
            step[dest] = (np.repeat(first + kk, tk) - 1 - slots).astype(np.int16)  # 0 = the first event after the feed
        dropped = 0
        if not keep_candidates:  # drop events on the feed's own candidates (item ids are shared by all splits)
            owner = np.repeat(np.arange(split.n_feeds, dtype=np.int64), np.diff(off))
            c_off = np.asarray(split.cand_off)
            c_owner = np.repeat(np.arange(split.n_feeds, dtype=np.int64), np.diff(c_off))
            hit = np.isin(owner << 32 | item.astype(np.int64), c_owner << 32 | np.asarray(split.cand_item).astype(np.int64))
            hit &= item > 0
            dropped = int(hit.sum())
            keep = ~hit
            vec, cat, etype, esrc, item, step, owner = vec[keep], cat[keep], etype[keep], esrc[keep], item[keep], step[keep], owner[keep]
            off = np.zeros(split.n_feeds + 1, dtype=np.int64)
            np.cumsum(np.bincount(owner, minlength=split.n_feeds), out=off[1:])
            counts = np.diff(off)
            n = int(off[-1])
        target = out_dir / split.path.name
        target.mkdir(parents=True, exist_ok=True)
        base = np.flatnonzero(chunk == a)
        for name, array in (("fut_off", off), ("fut_vec", vec), ("fut_cat", cat), ("fut_etype", etype),
                            ("fut_esrc", esrc), ("fut_item", item), ("fut_step", step), ("fut_new", new[base]),
                            ("fut_gap", gap[base])):
            np.save(target / f"{name}.npy", array)
        print(json.dumps({"chunk": split.path.name, "feeds_with_future": int((counts > 0).sum()), "events": n, "dropped": dropped,
                          "minutes": round((time.time() - started) / 60, 1)}), flush=True)


if __name__ == "__main__":
    main()
