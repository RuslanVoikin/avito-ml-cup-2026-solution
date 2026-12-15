"""Private-like val for item-vector students: hide val candidate vectors so that the coverage per listing-age bin (f4,
64 equal-width bins) matches the TEST coverage of that bin (test feeds are 6-10 d after the vector cutoff, val 2-5 d).
Writes <out>/val_i2v.npz (same table / hist_idx, masked cand_idx) + <out>/val_cand_masked.npy; rescore_nn.py --i2v-dir <out>.

    python -I scripts/make_valmask.py runs/i2v_tables runs/i2v_tables_valmask [seed]
"""
import sys
from pathlib import Path

import numpy as np


def main(src: Path, out: Path, seed: int) -> None:
    bins = 64
    cov = {}
    for name in ("val", "test"):
        f4 = np.load(f"data/compact/{name}/cand_f.npy", mmap_mode="r")[:, 3]
        z = np.load(src / f"{name}_i2v.npz")
        k = z["table"].shape[0] - 1
        has = z["cand_idx"] < k
        b = np.clip((f4 * bins).astype(int), 0, bins - 1)
        cov[name] = (b, has, np.bincount(b, has, bins) / np.maximum(np.bincount(b, minlength=bins), 1), z, k)
    b, has, cv, z, k = cov["val"]
    ct = cov["test"][2]
    keep_p = np.where(cv > 0, np.minimum(1.0, ct / np.maximum(cv, 1e-9)), 1.0)
    rng = np.random.default_rng(seed)
    drop = has & (rng.random(len(has)) >= keep_p[b])
    cand = z["cand_idx"].copy()
    cand[drop] = k
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "val_i2v.npz", table=z["table"], cand_idx=cand, hist_idx=z["hist_idx"])
    np.save(out / "val_cand_masked.npy", drop)
    print(f"val coverage {has.mean():.3f} -> {(cand < k).mean():.3f} (test {cov['test'][1].mean():.3f}); masked {drop.sum()} "
          f"candidates; keep share by f4 decile {[round(float(keep_p[i * bins // 10:(i + 1) * bins // 10].mean()), 2) for i in range(10)]}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 0)
