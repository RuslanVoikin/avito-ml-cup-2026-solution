"""Our 19 f5 columns: runs/proposals/build_xfeat_next.py of solution 1 with the folders given here instead of those of the training machine.
The computation is the original code; only its path constants and the list of train chunks (AVITO_CHUNKS) are set."""
import argparse
import os
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--solution1", type=Path, required=True)
ap.add_argument("--work", type=Path, required=True)
args = ap.parse_args()
sys.dont_write_bytecode = True
sys.path[:0] = [str(args.solution1 / "runs/proposals"), str(args.solution1 / "runs/proposals/d15t")]
import build_d15t as base  # noqa: E402

base.DC, base.RP, base.CHUNKS = args.work / "compact", args.work / "randp", os.environ["AVITO_CHUNKS"].split()
import build_d15t_v8 as v8  # noqa: E402  (takes the folder of the compact arrays from build_d15t)
import build_xfeat_next as columns  # noqa: E402

assert v8.DC == base.DC and columns.b is base
columns.SRC, columns.DST = args.work / "xfeat_f5r", args.work / "xfeat_f5n"
columns.main()
