"""Exposure-history features per candidate (2026-11-12): what the user was SHOWN before and did not interact with.

User histories hold interactions only; the user's EARLIER feeds (any split, same named user, strictly earlier timestamp,
the K most recent) say what was shown. A previous impression counts as "interacted" when its item is in the CURRENT feed's
history, otherwise as "skipped" (label-free, identical for train / val / test). Per candidate (float32, 6 columns):
  has_skip, max content cosine to skipped impressions, has_int, max cosine to interacted impressions,
  log1p(number of skipped) / 5, log1p(days since the latest previous feed) / 3     (all 0 without a previous feed)
Writes <out>/<split>_x.npy (read by GpuSplit(xfeat_dir=...) / train_nn.py --xfeat-dir). Val check 2026-11-12: 30 % of
val feeds covered; post-hoc z(int_max − skip_max) on nn-173 +0.0002 / +0.0003 (halves).

    python -I scripts/build_exposure.py runs/xfeat_exposure data/compact/train_000_063 ... data/compact/val data/compact/test
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

K_PREV = 5
N_X = 6


def feed_index(paths: list[str]):
    users, ts, sid, fid = [], [], [], []
    for s, p in enumerate(paths):
        u = np.load(f"{p}/user_id.npy").astype(np.int64); t = np.load(f"{p}/timestamp.npy").astype(np.int64)
        users.append(u); ts.append(t); sid.append(np.full(len(u), s, np.int32)); fid.append(np.arange(len(u), dtype=np.int64))
    users, ts, sid, fid = map(np.concatenate, (users, ts, sid, fid))
    order = np.lexsort((fid, sid, ts, users))
    return users[order], ts[order], sid[order], fid[order]


class Src:
    def __init__(self, p: str):
        self.off = np.load(f"{p}/cand_off.npy")
        self.item = np.load(f"{p}/cand_item.npy", mmap_mode="r"); self.ce = np.load(f"{p}/cand_emb.npy", mmap_mode="r")
        self.emb = np.load(f"{p}/emb.npy", mmap_mode="r"); self.inv = np.load(f"{p}/emb_inv_norm.npy", mmap_mode="r")

    def vecs(self, idx: np.ndarray):
        out = np.zeros((len(idx), 128), np.float32); ok = idx >= 0
        if ok.any():
            out[ok] = np.asarray(self.emb[idx[ok]], dtype=np.float32) * np.asarray(self.inv[idx[ok]], dtype=np.float32)[:, None]
        return out, ok

    def feed(self, f: int):
        r = slice(int(self.off[f]), int(self.off[f + 1]))
        v, ok = self.vecs(np.asarray(self.ce[r]))
        return np.asarray(self.item[r]).astype(np.int64), v, ok


def work(args):
    target, paths, out = args
    t0 = time.time()
    users, ts, sid, fid = feed_index(paths)
    s_t = paths.index(target)
    srcs = {}
    tgt = Src(target)
    hoff = np.load(f"{target}/hist_off.npy"); hitem = np.load(f"{target}/hist_item.npy", mmap_mode="r")
    n = len(tgt.off) - 1
    x = np.zeros((int(tgt.off[-1]), N_X), np.float32)
    pos = np.flatnonzero(sid == s_t)  # positions of the target's feeds in the sorted index
    pos = pos[np.argsort(fid[pos])]
    covered = 0
    for f in range(n):
        q = pos[f]; u = users[q]
        if u == 0:
            continue
        prev = []
        j = q - 1
        while j >= 0 and users[j] == u and len(prev) < K_PREV:
            if ts[j] < ts[q]:
                prev.append(j)
            j -= 1
        if not prev:
            continue
        hs = np.asarray(hitem[hoff[f]:hoff[f + 1]]).astype(np.int64)
        items, vv, oks = [], [], []
        for j in prev:
            s = int(sid[j])
            if s not in srcs:
                srcs[s] = tgt if s == s_t else Src(paths[s])
            it, v, ok = srcs[s].feed(int(fid[j]))
            items.append(it); vv.append(v); oks.append(ok)
        items = np.concatenate(items); vv = np.concatenate(vv); oks = np.concatenate(oks)
        inter = np.isin(items, hs)
        r = slice(int(tgt.off[f]), int(tgt.off[f + 1]))
        _, cv, cok = tgt.feed(f)
        sims = cv @ vv.T
        sk, ik = oks & ~inter, oks & inter
        if sk.any():
            x[r, 0] = 1.0; x[r, 1] = np.where(cok, sims[:, sk].max(1), 0.0)
        if ik.any():
            x[r, 2] = 1.0; x[r, 3] = np.where(cok, sims[:, ik].max(1), 0.0)
        x[r, 4] = np.log1p(float((~inter).sum())) / 5.0
        x[r, 5] = np.log1p((ts[q] - ts[prev[0]]) / 86400.0) / 3.0
        covered += 1
    name = Path(target).name
    np.save(Path(out) / f"{name}_x.npy", x)
    return f"{name}: feeds {n}, covered {covered} ({covered / max(n, 1):.3f}), rows with skipped {x[:, 0].mean():.3f}, {time.time() - t0:.0f} s"


def main(out: str, paths: list[str], workers: int) -> None:
    Path(out).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for line in ex.map(work, [(p, paths, out) for p in paths]):
            print(line, flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:], workers=int(__import__("os").environ.get("XFEAT_WORKERS", "10")))
