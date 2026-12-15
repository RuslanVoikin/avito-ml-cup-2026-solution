"""xfeat_f5n = xfeat_f5r (15 test-faithful f5 columns) + the 4 NEXT-appearance columns of T15n, for EVERY row of every split, so f5
students can take the next-appearance information as NN inputs (2026-11-16; prepared for a GPU family that runs only if the
11-17 public T15n probe is positive). Box CPU only; reads /workspace/avito/xfeat_f5r and the compact splits; writes
/workspace/avito/xfeat_f5n/<split>_x.npy (float16, 19 columns). Columns 15-18 = up_next, dn_next, clip(10 * (f5_next - f5_now)), up_next_long
(> 3 h), computed exactly as runs/proposals/d15t/build_d15t_v8.py: train rows against the build_f5dyn v2 randomized pool (seed 0,
P > 0.5, 28595 / 4 feeds per day, 4-day blocks) — here for ALL train rows, not only the randomized ones (as xfeat_f5r does); val / test
against their own split.
    cd /workspace/avito && nice -n 19 env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 .venv/bin/python -I runs/proposals/build_xfeat_next.py
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/workspace/d15t")
import build_d15t as b  # noqa: E402
from build_d15t_v8 import nxt, rows_of  # noqa: E402

SRC, DST = Path("/workspace/avito/xfeat_f5r"), Path("/workspace/avito/xfeat_f5n"); T0 = time.time()


def log(m):
    print(f"[{time.time() - T0:6.0f} s] {m}", flush=True)


def write(name, x4):
    x15 = np.load(SRC / f"{name}_x.npy", mmap_mode="r"); assert x15.shape == (len(x4), 15), (name, x15.shape, len(x4))
    out = np.empty((len(x4), 19), np.float16); out[:, :15] = x15; out[:, 15:] = x4.astype(np.float16)
    np.save(DST / f"{name}_x.npy", out); log(f"{name}: {len(x4)} rows, up_next share {x4[:, 0].mean():.4f}")


def main():
    DST.mkdir(exist_ok=True)
    parts, rr = [], []
    for name in b.CHUNKS:
        item, t, f5, feed = rows_of(name); p = np.load(b.RP / f"{name}_randp.npy")
        parts.append((name, item, t, f5, feed, p)); rr.append((p > 0.5)[feed])
    t_min = min(int(x[2].min()) for x in parts); t_max = max(int(x[2].max()) for x in parts); span = (t_max - t_min) / 86400.0
    n_rand = sum(int((x[5] > 0.5).sum()) for x in parts); keep_frac = min(1.0, (28595 / 4.0) * span / max(n_rand, 1))
    rng = np.random.default_rng(0); pool = []
    for (name, item, t, f5, feed, p), r in zip(parts, rr):    # identical pool draw to build_d15t_v8.train_next
        keep = rng.random(int(feed.max()) + 1) < keep_frac
        m = keep[feed] & r; pool.append((item[m], t[m], f5[m]))
    pi = np.concatenate([x[0] for x in pool]); pt = np.concatenate([x[1] for x in pool]); pf = np.concatenate([x[2] for x in pool])
    block = int(4 * 86400); pb = (pt - t_min) // block
    log(f"pool {len(pi)} rows (keep_frac {keep_frac:.3f})")
    for (name, item, t, f5, feed, p), r in zip(parts, rr):
        x = np.zeros((len(item), 4), np.float32); rb = (t - t_min) // block
        for bb in np.unique(rb):
            m = rb == bb; q = pb == bb
            x[m] = nxt(item[m], t[m], f5[m], pi[q], pt[q], pf[q], min(t_min + (int(bb) + 1) * block, t_max))
        write(name, x)
    for name in ("val", "test"):
        i, t, f5, _ = rows_of(name)
        write(name, nxt(i, t, f5, i, t, f5, int(t.max())))
    log("done")


if __name__ == "__main__":
    main()
