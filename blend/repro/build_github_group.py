"""Level 1, step 9: the eight students of the open solution (base versions) -> their group file.

The open solution is github.com/hivaze/avito-personal-ranking-2026 (MIT licence).  Eight of its students are used:
two seeds x {full recipe, popularity-light recipe} x {as published, + our 19 f5 input columns}.  Every student is z-scored
within the feed; then, by kind (mean of the two seeds):

    f5_only = (2 * full_f5 + light_f5) / 3          as_is = (2 * full + light) / 3
    group   = z( (3 * f5_only + as_is) / 4 )        (students with the f5 columns : students without = 3 : 1)

Reads  runs/<dir>/<student>_<split>.parquet  (feed_id, item_id, score), writes  <out>/hz31_<split>.parquet  (the same columns,
score float64, rows in the order of data/compact/<split>).  The numbers are those of the tool that built the submitted
files (runs/agents/research_1123/hz_regroup_build.py); only the other group variants and the read-outs are left out.

    python -I repro/build_github_group.py --out repro_out/level1/github_group [--splits test val]
"""
import argparse
import hashlib
import os
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(os.environ.get("AVITO_ROOT") or Path(__file__).resolve().parents[1])
STUDENTS = {"full": ["hz_stage1/hz_s961", "hz_h3/hz_s962"], "full_f5": ["hz_stage1/hz_s961f", "hz_h3/hz_s962f"],
            "light": ["hz_stage1b/hz_p961", "hz_h4/hz_p962"], "light_f5": ["hz_stage1b/hz_p961f", "hz_h4/hz_p962f"]}
EXPECTED = {"hz31_test.parquet": "a3dfeeaad202e0803bb46fb2831cc115", "hz31_val.parquet": "9590d9560479ab9b45f67e43974153bf"}


class Split:
    def __init__(self, name):
        base = ROOT / "data/compact" / name
        self.name = name
        self.off = np.load(base / "cand_off.npy").astype(np.int64)
        self.sizes = np.diff(self.off)
        self.n = len(self.sizes)
        self.feed = np.repeat(np.arange(self.n), self.sizes)
        self.fid = np.repeat(np.load(base / "feed_id.npy").astype(np.int64), self.sizes)
        self.item = np.load(base / "cand_item.npy").astype(np.int64)

    def z(self, values):
        centred = values - (np.bincount(self.feed, values, self.n) / self.sizes)[self.feed]
        return centred / (np.sqrt(np.bincount(self.feed, centred * centred, self.n) / self.sizes)[self.feed] + 1e-9)

    def member(self, stem):
        path = ROOT / "runs" / f"{stem}_{self.name}.parquet"
        table = pl.read_parquet(path, columns=["feed_id", "item_id", "score"])
        theirs = (table["feed_id"].to_numpy().astype(np.int64) << 32) | table["item_id"].to_numpy().astype(np.int64)
        ours = (self.fid << 32) | self.item
        score = table["score"].to_numpy().astype(np.float64)
        if len(theirs) != len(ours):
            raise SystemExit(f"{path}: {len(theirs)} rows, the split has {len(ours)}")
        a, b = np.argsort(ours, kind="stable"), np.argsort(theirs, kind="stable")
        if not np.array_equal(ours[a], theirs[b]):
            raise SystemExit(f"{path}: keys differ from the split's")
        out = np.empty(len(ours))
        out[a] = score[b]
        if not np.isfinite(out).all():
            raise SystemExit(f"{path}: non-finite scores")
        return out


ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--splits", nargs="+", default=["test"], choices=["test", "val"])
args = ap.parse_args()
out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
notes = []
for name in args.splits:
    sp = Split(name)
    zs = {kind: np.mean([sp.z(sp.member(stem)) for stem in stems], 0) for kind, stems in STUDENTS.items()}
    f5_only = (2 * zs["full_f5"] + zs["light_f5"]) / 3
    as_is = (2 * zs["full"] + zs["light"]) / 3
    values = sp.z((3 * f5_only + as_is) / 4)
    path = out_dir / f"hz31_{name}.parquet"
    pl.DataFrame({"feed_id": sp.fid.astype(np.int32), "item_id": sp.item.astype(np.int32), "score": values}).write_parquet(path)
    md5 = hashlib.md5(path.read_bytes()).hexdigest()
    notes.append(f"{path.name} md5 {md5[:8]} ({'as stored' if md5 == EXPECTED[path.name] else 'stored file: ' + EXPECTED[path.name][:8]})")
print("group of the open solution: " + ", ".join(notes))
