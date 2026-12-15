"""f5 audit 11-16, step 5: LABEL-FREE share of T15s an f5 student already carries (beta), for the structural T15s scale
    s = 1 - sum_j w_j * beta_j      (w_j = blend weight of f5 student j; beta_j = 1 would give the old 's = share' rule).
beta_j = within-feed slope of (z_j - mean z of the non-f5 members) on T15s/a, read on val, public and private test rows (no
labels). Twin-based beta (f5 student minus its f5-blind twin) for nn-252 / 254 is in b3_scale.log (0.29-0.31); this twin-free
version is for students without a twin (e.g. tonight's nn-271..274).
    nice -n 19 env OMP_NUM_THREADS=1 .venv/bin/python -I runs/agents/f5audit_1116/b5_beta.py [--students nn-252,nn-254]
        [--nonf5 nn-184,nn-192,nn-194,nn-231,nn-233] [--suffix -snap]
"""
import argparse
import json

import numpy as np


def wz(off, x):
    cnt = np.diff(off); feed = np.repeat(np.arange(len(cnt)), cnt); x = np.nan_to_num(np.asarray(x, np.float64))
    c = x - (np.bincount(feed, x, len(cnt)) / cnt)[feed]
    return c / (np.sqrt(np.bincount(feed, c * c, len(cnt)) / cnt)[feed] + 1e-9)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--students", default="nn-252,nn-254")
    ap.add_argument("--nonf5", default="nn-184,nn-192,nn-194,nn-231,nn-233"); ap.add_argument("--suffix", default="-snap")
    args = ap.parse_args()
    a = json.load(open("runs/proposals/d15t/out/report.json"))["calibration"]["a"]
    for split in ("val", "test"):
        D = f"data/compact/{split}"; off = np.load(f"{D}/cand_off.npy").astype(np.int64); n = len(off) - 1; cnt = np.diff(off)
        feed = np.repeat(np.arange(n), cnt); ts = np.load(f"{D}/timestamp.npy").astype(np.int64)
        T = wz(off, np.load(f"runs/proposals/d15t/out/T15s_{split}.npy").astype(np.float64))   # direction only
        Tr = np.load(f"runs/proposals/d15t/out/T15s_{split}.npy").astype(np.float64) / a
        Tc = Tr - (np.bincount(feed, Tr, n) / cnt)[feed]
        zN = np.mean([wz(off, np.load(f"runs/remote/{m}{args.suffix}/{split}_scores.npy")) for m in args.nonf5.split(",")], 0)
        parts = {"val": np.ones(n, bool)}
        if split == "test":
            order = np.argsort(ts, kind="stable"); pub = np.zeros(n, bool); pub[order[: int(round(0.3 * n))]] = True
            parts = {"public": pub, "private": ~pub}
        for st in args.students.split(","):
            d = wz(off, np.load(f"runs/remote/{st}{args.suffix}/{split}_scores.npy")) - zN
            dc = d - (np.bincount(feed, d, n) / cnt)[feed]
            msg = []
            for pn, fm in parts.items():
                r = fm[feed]; b = float((dc[r] * Tc[r]).sum() / (Tc[r] ** 2).sum())
                msg.append(f"{pn} beta {b:.3f}")
            print(f"{st:8s} vs mean({args.nonf5}): " + " | ".join(msg), flush=True)
        del T


if __name__ == "__main__":
    main()
