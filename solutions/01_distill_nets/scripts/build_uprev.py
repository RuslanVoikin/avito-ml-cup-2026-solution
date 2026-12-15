"""Earlier-user-embedding features per candidate (2026-11-12): how close a candidate is to what the user WAS.

The user embedding of a feed is Avito's two-tower user vector at that moment (item actions + search queries). The same
named user's EARLIER feeds (any split, strictly earlier timestamp) carry older versions of it: interests that have left
the current vector and the 256-event history. Per candidate (float32, 4 columns):
  has_prev, cos(candidate, user embedding of the latest earlier feed), cos(current user embedding, that embedding),
  log1p(days since that feed) / 3                                                   (all 0 without an earlier feed)
Writes <out>/<split>_u.npy for every compact split given (usable as --xfeat-dir columns or by scripts/apply_uprev.py).
Val check 2026-11-12 (30 % of val feeds, 29 % of test feeds covered): post-hoc 0.08 · z(cos(candidate, u_prev)) on Gx
+0.0005 (halves +0.0007 / +0.0003), on G-hyb +0.0003; with only earlier feeds ≥ 6.5 d old (test-like gaps) +0.0002…0.0004.

    python -I scripts/build_uprev.py data/features_uprev --zip competition.zip data/compact/val data/compact/test
    python -I scripts/build_uprev.py runs/xfeat_uprev data/compact/train_000_063 ... data/compact/val data/compact/test

--zip reads the train feeds (user_id, timestamp, user_embedding) straight from the competition archive when the train
chunks are not available in the compact format; the compact splits given are both sources and targets.
"""
import io
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

SHIFT = 33  # timestamps fit in 33 bits


def zip_train_feeds(path: str):
    import pyarrow.parquet as pq
    z = zipfile.ZipFile(path)
    parts = sorted(i.filename for i in z.infolist() if "/train/impressions/" in i.filename and i.filename.endswith(".parquet"))
    users, ts, emb = [], [], []
    for name in parts:
        t = pq.ParquetFile(io.BytesIO(z.read(name))).read(columns=["user_id", "timestamp", "user_embedding"])
        users.append(t.column("user_id").to_numpy().astype(np.int64)); ts.append(t.column("timestamp").to_numpy().astype(np.int64))
        emb.append(t.column("user_embedding").combine_chunks().flatten().to_numpy(zero_copy_only=False).astype(np.int8).reshape(-1, 128))
    return np.concatenate(users), np.concatenate(ts), np.concatenate(emb)


def main() -> None:
    args = sys.argv[1:]
    out = Path(args.pop(0)); zip_path = None
    if "--zip" in args:
        i = args.index("--zip"); zip_path = args[i + 1]; del args[i:i + 2]
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    users, ts, emb = [], [], []
    if zip_path:
        u, t, e = zip_train_feeds(zip_path); users.append(u); ts.append(t); emb.append(e)
    for p in args:
        users.append(np.load(f"{p}/user_id.npy").astype(np.int64)); ts.append(np.load(f"{p}/timestamp.npy").astype(np.int64))
        emb.append(np.load(f"{p}/user_emb.npy"))
    users, ts, emb = np.concatenate(users), np.concatenate(ts), np.concatenate(emb)
    named = users != 0
    users, ts, emb = users[named], ts[named], emb[named]
    key = users * (1 << SHIFT) + ts
    order = np.argsort(key, kind="stable"); key, users, ts, emb = key[order], users[order], ts[order], emb[order]
    print(f"index: {len(key)} named feeds ({time.time() - t0:.0f}s)", flush=True)

    for p in args:
        name = Path(p).name
        off = np.load(f"{p}/cand_off.npy"); n = len(off) - 1
        u = np.load(f"{p}/user_id.npy").astype(np.int64); t = np.load(f"{p}/timestamp.npy").astype(np.int64)
        ue = np.load(f"{p}/user_emb.npy"); ce = np.load(f"{p}/cand_emb.npy", mmap_mode="r")
        table = np.load(f"{p}/emb.npy", mmap_mode="r"); inv = np.load(f"{p}/emb_inv_norm.npy", mmap_mode="r")
        prev = np.searchsorted(key, u * (1 << SHIFT) + t, side="left") - 1  # latest strictly earlier feed of the same user
        ok = (u != 0) & (prev >= 0) & (users[np.maximum(prev, 0)] == u)
        x = np.zeros((off[-1], 4), np.float32)
        for f in np.flatnonzero(ok):
            a, b = int(off[f]), int(off[f + 1])
            idx = np.asarray(ce[a:b]); has = idx >= 0; idx = np.maximum(idx, 0)
            c = np.asarray(table[idx], dtype=np.float32) * (np.asarray(inv[idx], dtype=np.float32) * has)[:, None]
            up = emb[prev[f]].astype(np.float32); up /= np.linalg.norm(up) + 1e-6
            un = ue[f].astype(np.float32); un /= np.linalg.norm(un) + 1e-6
            x[a:b, 0] = 1.0; x[a:b, 1] = c @ up; x[a:b, 2] = float(un @ up)
            x[a:b, 3] = np.log1p((t[f] - ts[prev[f]]) / 86400.0) / 3.0
        np.save(out / f"{name}_u.npy", x)
        gap = (t[ok] - ts[prev[ok]]) / 86400.0
        print(f"{name}: feeds with an earlier feed {ok.mean():.3f}, rows {float((x[:, 0] > 0).mean()):.3f}, "
              f"gap days q25/50/75 {np.quantile(gap, [.25, .5, .75]).round(1)} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
