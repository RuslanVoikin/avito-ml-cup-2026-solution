"""The f5 columns, the f5 terms over teacher 16 and the teachers with these terms: the original code of runs/proposals with the folders given here.

    f5_layer.py PART --solution1 DIR --work DIR [--threads N]
PART: columns (build_xfeat_next.py), term_t15 / term_t15s / term_t15n (d15t/build_d15t.py, _v3, _v8), teacher_t15s / teacher_t15n / teacher_t15n_cf.
Only path constants and the list of train chunks (AVITO_CHUNKS) are set. "valdense" of the terms was a diagnostic on val with a denser pool of later
feeds; nothing reads its files, here it is computed from the ordinary val columns.
"""
import argparse
import os
import sys
from pathlib import Path

PARTS = {"columns": "build_xfeat_next", "term_t15": "build_d15t", "term_t15s": "build_d15t_v3", "term_t15n": "build_d15t_v8",
         "teacher_t15s": "build_teacher_t15s", "teacher_t15n": "build_teacher_t15n", "teacher_t15n_cf": "build_teacher_t15n_cf"}
ap = argparse.ArgumentParser()
ap.add_argument("part", choices=PARTS)
ap.add_argument("--solution1", type=Path, required=True)
ap.add_argument("--work", type=Path, required=True)
ap.add_argument("--threads", type=int, default=12)
args = ap.parse_args()
work = args.work.resolve()
sys.dont_write_bytecode = True
sys.path[:0] = [str(args.solution1 / "runs/proposals"), str(args.solution1 / "runs/proposals/d15t")]
import build_d15t as base  # noqa: E402

base.ROOT, base.OUT = work, work / "runs/proposals/d15t/out"
base.XF = base.XFD = work / "xfeat_f5r"
base.MT, base.RP, base.DC, base.TCH = work / "runs/multi_clean_tables", work / "runs/randp", work / "data/compact", work / "runs/teacher16"
base.CHUNKS = os.environ["AVITO_CHUNKS"].split()
base.load_split.__defaults__ = (None, base.XF)      # the default folder was fixed when the function was defined
module = __import__(PARTS[args.part])               # the other modules take the folders from build_d15t
if args.part == "columns":
    module.SRC, module.DST = work / "xfeat_f5r", work / "xfeat_f5n"
elif args.part == "teacher_t15s":
    module.OUTT = work / "runs/teacherT15"
elif args.part == "teacher_t15n":
    module.OUTT = work / "runs/teacherT15n"
elif args.part == "teacher_t15n_cf":
    module.SRC, module.OUTT, module.XFN = work / "runs/teacherT15n", work / "runs/teacherT15n_cf", work / "xfeat_f5n"
left = {f"{m}.{k}": str(v) for m in {"build_d15t", PARTS[args.part], *({"build_d15t_v8"} & set(sys.modules))} for k, v in vars(sys.modules[m]).items()
        if isinstance(v, Path) and str(v).startswith("/workspace")}
assert not left, f"folders of the training machine are still set: {left}"
sys.argv = [PARTS[args.part]] + (["--k", "5", "--threads", str(args.threads)] if args.part == "teacher_t15n_cf" else [])
module.main()
