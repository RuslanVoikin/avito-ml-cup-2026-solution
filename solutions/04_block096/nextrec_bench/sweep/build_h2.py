#! /usr/bin/env python3
"""Кэш heur2 в float16 для быстрых прогонов: столбцы heur2 (202) из хранилища blend7 data/cache/GBF/all_<кэш>.npy
-> data/cache/H2F/h2_<кэш>.npy [строк кэша, 202] + names.json. Есть для M, val, test (для A хранилища нет — там heur2 на лету).

    python nextrec_bench/sweep/build_h2.py"""
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "data/cache"
GBF, OUT = ROOT / "GBF", ROOT / "H2F"
OUT.mkdir(exist_ok=True)
names = json.loads((GBF / "names.json").read_text())
lo = names.index("d_std")
h2 = names[lo:lo + 202]
assert len(h2) == 202 and names[lo + 202] == "cat"
(OUT / "names.json").write_text(json.dumps(h2))
for tag in ("b1_val", "b1_test", "BM_train"):
    dst = OUT / f"h2_{tag}.npy"
    if dst.exists():
        print("уже есть", dst)
        continue
    if not (GBF / f"all_{tag}.npy").exists():      # хранилища этого кэша нет (например, мини-стенда BM_train) — пропуск
        print("нет хранилища", GBF / f"all_{tag}.npy")
        continue
    src = np.load(GBF / f"all_{tag}.npy", mmap_mode="r")
    tmp = OUT / f"h2_{tag}.tmp.npy"
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(src.shape[0], 202))
    t0, step = time.time(), 2_000_000
    for s in range(0, src.shape[0], step):
        x = np.asarray(src[s:s + step, lo:lo + 202])
        out[s:s + step] = np.clip(np.nan_to_num(x, nan=0.0, posinf=6e4, neginf=-6e4), -6e4, 6e4).astype(np.float16)
    out.flush()
    del out
    tmp.rename(dst)
    print(f"{dst}: {src.shape[0]:,} строк, {time.time() - t0:.0f} с", flush=True)
