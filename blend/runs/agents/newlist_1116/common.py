"""Shared helpers for the newlist_1116 experiments (read-only on project data)."""
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
from avito.io import Split  # noqa: E402
from avito.metric import ndcg_per_feed  # noqa: E402

F4_ANCHOR = np.array([0.0, 0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 0.90, 1.0])
LOG_AGE_DAYS = np.log(np.array([0.01, 0.11, 0.52, 2.25, 6.2, 30.0, 124.0, 588.0, 3000.0]))
D = "runs/proposals/data_1115"


def cutoff():
    paths = ["data/compact/train16"] if Path("data/compact/train16/timestamp.npy").exists() else sorted(glob.glob("data/compact/train_*_*"))
    return max(int(np.load(f"{q}/timestamp.npy", mmap_mode="r").max()) for q in paths)


def load_split(name):
    s = Split(f"data/compact/{name}")
    off = np.asarray(s.cand_off).astype(np.int64); n = len(off) - 1; cnt = np.diff(off); feed = np.repeat(np.arange(n), cnt)
    t = np.asarray(s.timestamp).astype(np.int64)[feed]
    f4 = np.asarray(s.cand_f)[:, 3].astype(np.float64)
    age = np.exp(np.interp(np.nan_to_num(f4, nan=0.5), F4_ANCHOR, LOG_AGE_DAYS))
    cut = cutoff()
    pc = (age < (t - cut) / 86400.0) & ~np.isnan(f4)
    out = dict(split=s, off=off, n=n, cnt=cnt, feed=feed, age=age, pc=pc, f4nan=np.isnan(f4), t=t, cut=cut)
    if name == "val":
        out["y"] = np.asarray(s.cand_target).astype(np.float64)
    return out


def feed_z(score, off):
    n = np.diff(off); feed = np.repeat(np.arange(len(n)), n)
    mean = np.add.reduceat(score, off[:-1]) / n
    var = np.add.reduceat(score ** 2, off[:-1]) / n - mean ** 2
    return (score - mean[feed]) / np.sqrt(np.maximum(var, 1e-12))[feed]


def t15_term(split):
    a = json.loads(Path("runs/proposals/d15t/out/report.json").read_text())["calibration"]["a"]
    return np.load(f"runs/proposals/d15t/out/T15s_{split}.npy").astype(np.float64) / a


def rule_term(split_obj):
    from apply_item_dynamics import dynamics_term
    return dynamics_term(split_obj, 0.2, -0.05, -0.45, 0.3)[0]
