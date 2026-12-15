"""f5-aware teacher (2026-11-15): t18 = t16 + B's hand f5 rule on the TRAIN rows, the rule's indicators taken from
the test-faithful f5 inputs (scripts/build_f5dyn.py --randp: columns 1 up, 2 down, 3 frozen, 5 short-up).
Students WITH f5 inputs distilled from teacher16 are pulled back toward an f5-blind ranking; this teacher carries the same rule
the blends add post hoc (weights in z units: +0.2 / -0.05 / -0.45 / +0.3). Use it only for students that see the f5 inputs.
    python -I scripts/build_teacher_f5.py --teacher runs/teacher16 --f5 /workspace/avito/xfeat_f5r --out runs/teacher18 \
        data/compact/train_000_063 ...
"""
import argparse
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--teacher", required=True); ap.add_argument("--f5", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--weights", default="0.2,-0.05,-0.45,0.3"); ap.add_argument("splits", nargs="+")
a = ap.parse_args(); w = [float(v) for v in a.weights.split(",")]; out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
for sp in a.splits:
    name = Path(sp).name
    t = np.load(f"{a.teacher}/{name}_scores.npy").astype(np.float32)
    x = np.load(f"{a.f5}/{name}_x.npy", mmap_mode="r")
    assert len(x) == len(t), (name, len(x), len(t))
    term = (w[0] * (np.asarray(x[:, 1]) > 0) + w[1] * (np.asarray(x[:, 2]) > 0) + w[2] * (np.asarray(x[:, 3]) > 0)
            + w[3] * (np.asarray(x[:, 5]) > 0)).astype(np.float32)
    np.save(out / f"{name}_scores.npy", t + term)
    print(f"{name}: rows {len(t)}, rows with a non-zero term {float((term != 0).mean()):.4f}, teacher sd {float(t.std()):.3f}", flush=True)
