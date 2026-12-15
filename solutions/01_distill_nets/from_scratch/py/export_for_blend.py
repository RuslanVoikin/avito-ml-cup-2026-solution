"""$WORK/for_blend: what the blend reads from solution 1, in the folder layout of the archive (blend/manifests/level1_inputs.tsv)."""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--run-json", type=Path, required=True)
ap.add_argument("--work", type=Path, required=True)
args = ap.parse_args()
work = args.work.resolve(); out = work / "for_blend"
rows = {s: int(np.load(work / f"data/compact/{s}/cand_off.npy")[-1]) for s in ("val", "test")}


def put(source: Path, target: Path, split: str) -> None:
    scores = np.load(source, mmap_mode="r")
    if scores.shape != (rows[split],) or not np.isfinite(scores).all():
        raise SystemExit(f"{source}: shape {scores.shape}, expected {rows[split]} finite scores")
    target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(source, target)


count = 0
for record in sorted(args.run_json.glob("nn-*.json")):
    name = record.stem; run = work / "runs" / name; polished = json.loads(record.read_text()).get("polish")
    for split in ("val", "test"):     # base networks: <name>-snap/<split>_scores.npy, polished ones: <name>/<split>_scores_snap.npy
        put(run / f"{split}_scores_snap.npy", out / "runs/remote" / (f"{name}/{split}_scores_snap.npy" if polished else f"{name}-snap/{split}_scores.npy"), split); count += 1
    (out / "runs/remote" / name).mkdir(parents=True, exist_ok=True); shutil.copyfile(run / "run.json", out / "runs/remote" / name / "run.json")
for tree in ("lgb-c0123-c1n", "r1-c0-c1", "r1-c0-c1leak0"):
    for split in ("val", "test"):
        put(work / f"gbdt/predictions/{tree}/{split}_scores.npy", out / f"runs/remote/{tree}/{split}_scores.npy", split); count += 1
for term in ("T15n", "T15s"):
    for split in ("val", "test"):
        put(work / f"runs/proposals/d15t/out/{term}_{split}.npy", out / f"runs/proposals/d15t/out/{term}_{split}.npy", split); count += 1
shutil.copyfile(work / "runs/proposals/d15t/out/report.json", out / "runs/proposals/d15t/out/report.json")
(out / "data").mkdir(exist_ok=True)
for folder in ("compact", "features", "features_chg16", "features_exposure", "features_fp", "features_views16"):
    link = out / "data" / folder
    if link.is_symlink():
        link.unlink()
    link.symlink_to(work / "data" / folder)
print(f"{count} prediction files and 6 feature folders in {out}")
