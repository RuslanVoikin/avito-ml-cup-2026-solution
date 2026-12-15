"""Our 19 f5 columns into the feature cache of the open solution (f5n_00 .. f5n_18): jobs/box/hivaze/hz_f5n_features.py with the folders
given here. The recipes that script also writes are stored in third_party/hivaze_changes, so only its array part runs."""
import argparse
import os
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--jobs", type=Path, required=True)
ap.add_argument("--work", type=Path, required=True)
args = ap.parse_args()
sys.dont_write_bytecode = True
sys.path.insert(0, str(args.jobs))
import hz_f5n_features as f5n  # noqa: E402

art = args.work / "hivaze/artifacts"
f5n.FC, f5n.FL = art / "feature_cache", art / "data/flat"
f5n.DC, f5n.XF, f5n.CHUNKS = args.work / "compact", args.work / "xfeat_f5n", os.environ["AVITO_CHUNKS"].split()
for split in ("val", "test", "train"):
    (f5n.FC / split).mkdir(parents=True, exist_ok=True)
    f5n.write_split(split)
f5n.log("done")
