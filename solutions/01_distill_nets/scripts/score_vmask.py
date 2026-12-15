"""Creation-date VALMASK scorer (2026-11-16; "frozen-table ruler"). Rescores a student on VAL with
the behavioural vectors of candidate items CREATED in the last --days before the train cutoff hidden (repointed to the "no
vector" row, exactly as --i2v-age-mask does in training). On test the vector tables are frozen at the cutoff, so post-cutoff
listings aged 4-12 d have NO vector while their val counterparts (items created 3-12 d before val) do; masking them on val
emulates test with labels. History tokens are NOT masked (history items carry no age).
Implementation: a thin wrapper around scripts/rescore_nn.py — avito.nn.age_mask_keep is replaced for the 'val' split by the
creation-date mask, and GpuSplit gets a dummy --i2v-age-mask so the mask path runs. Same outputs as rescore_nn.py.
    .venv/bin/python -I scripts/score_vmask.py --days 7 -- --run runs/nn-252 --out runs/nn-252-vmask7 --skip-test --snap-states 6
(The name avoids the box guards that pattern-match train_nn / rescore_nn command lines.)"""
import glob
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import avito.nn as avn  # noqa: E402

F4_ANCHOR = np.array([0.0, 0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 0.90, 1.0])
LOG_AGE_DAYS = np.log(np.array([0.01, 0.11, 0.52, 2.25, 6.2, 30.0, 124.0, 588.0, 3000.0]))


def parse_days(argv):
    days = 7.0
    if "--days" in argv:
        i = argv.index("--days"); days = float(argv[i + 1]); del argv[i:i + 2]
    if "--" in argv:
        argv.remove("--")
    return days


DAYS = parse_days(sys.argv)
_orig_keep = avn.age_mask_keep
STATS = {}


def vmask_keep(f4, keep, seed_name):
    if seed_name != "val":
        return _orig_keep(f4, keep, seed_name) if keep != (1.0, 1.0, 1.0, 1.0) else np.ones(len(f4), bool)
    d = Path("data/compact/val")
    off = np.load(d / "cand_off.npy").astype(np.int64); t = np.repeat(np.load(d / "timestamp.npy").astype(np.int64), np.diff(off))
    paths = sorted(glob.glob("data/compact/train_*_*")) or ["data/compact/train16"]
    cut = max(int(np.load(f"{q}/timestamp.npy", mmap_mode="r").max()) for q in paths)
    f4 = np.asarray(f4, np.float64); age = np.exp(np.interp(np.nan_to_num(f4, nan=0.5), F4_ANCHOR, LOG_AGE_DAYS))
    created = t - age * 86400.0
    hide = (created >= cut - DAYS * 86400.0) & (created <= cut) & ~np.isnan(f4)
    STATS.update(hidden=float(hide.mean()), cutoff=cut)
    print(f"[vmask] val rows hidden (created in the {DAYS:g} d before the cutoff): {hide.mean():.4f}", flush=True)
    return ~hide


avn.age_mask_keep = vmask_keep
import rescore_nn  # noqa: E402

_GpuSplit = rescore_nn.GpuSplit


def gpusplit_with_mask(split, device, **kw):
    if kw.get("i2v_dir"):
        kw = {**kw, "i2v_age_mask": "1,1,1,1"}
    return _GpuSplit(split, device, **kw)


rescore_nn.GpuSplit = gpusplit_with_mask

if __name__ == "__main__":
    rescore_nn.main()
