"""Past-contact similarity (2026-11-13 research): for every candidate of an eval split (val / test), the maximum content
cosine to the items its user CONTACTED in train feeds (train labels; train precedes val and test, so it is the past).
History events do not mark contacts (contacted items show up as ordinary views), so "what this user actually answered" is
information the network does not have. Writes <out>/<split>_pastc.npz with, per candidate row, max_cos (NaN if the user
has no past contact) and, per feed, n_contacts.

    python -I scripts/past_contacts_signal.py runs/pastc data/compact/val data/compact/test --train data/compact/train_000_063 ...
"""
import argparse
import time
from pathlib import Path

import numpy as np

from avito.io import Split


def unit_rows(split: Split, emb_idx: np.ndarray) -> np.ndarray:
    """Unit content vectors of the given emb-table rows of a split (int8 table, inverse norms)."""
    out = np.zeros((len(emb_idx), split.emb.shape[1]), np.float32)
    ok = emb_idx >= 0
    rows = emb_idx[ok].astype(np.int64)
    order = np.argsort(rows)
    vec = np.asarray(split.emb[rows[order]], dtype=np.float32) * np.asarray(split.emb_inv_norm)[rows[order]][:, None]
    tmp = np.empty_like(vec); tmp[order] = vec
    out[ok] = tmp
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-6)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("evals", nargs="+"); ap.add_argument("--train", nargs="+", required=True)
    args = ap.parse_args()
    started = time.time()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    evals = [Split(p) for p in args.evals]
    wanted = np.unique(np.concatenate([np.asarray(s.user_id).astype(np.int64) for s in evals]))
    wanted = wanted[wanted != 0]
    users, vecs = [], []
    for path in args.train:
        s = Split(path)
        uid = np.asarray(s.user_id).astype(np.int64)
        off = np.asarray(s.cand_off)
        feed_ok = np.isin(uid, wanted)
        row_feed = np.repeat(np.arange(len(uid)), np.diff(off))
        rows = np.flatnonzero(feed_ok[row_feed] & (np.asarray(s.cand_target) > 0))
        users.append(uid[row_feed[rows]])
        vecs.append(unit_rows(s, np.asarray(s.cand_emb)[rows]))
        print(f"{s.path.name}: contacts of eval users {len(rows)}, {(time.time() - started) / 60:.1f} min", flush=True)
    users = np.concatenate(users); vecs = np.concatenate(vecs)
    order = np.argsort(users, kind="stable"); users, vecs = users[order], vecs[order]
    starts = np.searchsorted(users, wanted); ends = np.searchsorted(users, wanted, side="right")
    for s in evals:
        uid = np.asarray(s.user_id).astype(np.int64); off = np.asarray(s.cand_off)
        n_feeds = len(uid)
        cand = unit_rows(s, np.asarray(s.cand_emb))
        max_cos = np.full(int(off[-1]), np.nan, np.float32); n_contacts = np.zeros(n_feeds, np.int32)
        for f in range(n_feeds):
            if uid[f] == 0:
                continue
            k = np.searchsorted(wanted, uid[f])
            if k >= len(wanted) or wanted[k] != uid[f] or ends[k] == starts[k]:
                continue
            past = vecs[starts[k]:ends[k]]
            n_contacts[f] = len(past)
            max_cos[off[f]:off[f + 1]] = (cand[off[f]:off[f + 1]] @ past.T).max(1)
        np.savez(out / f"{s.path.name}_pastc.npz", max_cos=max_cos, n_contacts=n_contacts)
        print(f"{s.path.name}: feeds with past contacts {np.mean(n_contacts > 0):.3f}, median contacts {int(np.median(n_contacts[n_contacts > 0])) if (n_contacts > 0).any() else 0}, "
              f"{(time.time() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
