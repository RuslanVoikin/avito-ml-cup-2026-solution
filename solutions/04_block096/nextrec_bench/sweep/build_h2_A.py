#! /usr/bin/env python3
"""Кэш heur2 в float16 для A (весь train, 247 млн строк): heur2.heur2_feats на GPU по 256 лент
-> data/cache/H2F/h2_b1_full_train.npy [строк кэша, 202] (~100 ГБ), в порядке строк кэша, как sweep/build_h2.py.
С ним прогоны на A читают группы h2_* из кэша, а не считают heur2 в каждой эпохе.

    python nextrec_bench/sweep/build_h2_A.py"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data as D  # noqa: E402

H2 = D.H2
FEEDS = 256


def main():
    D.USE_PACK, D.USE_H2 = False, False
    c = D.load_split("train", "A")
    dst = D.H2F_DIR / f"h2_{c.path.parent.name}_{c.path.name}.npy"
    if dst.exists():
        print("уже есть", dst)
        return
    tmp = dst.with_suffix(".tmp.npy")
    n = int(c.coff[-1])
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(n, 202))
    t0 = time.time()
    for s in range(0, len(c), FEEDS):
        e = min(s + FEEDS, len(c))
        with torch.no_grad():
            b = D.gather(c, np.arange(s, e), "cuda")
            fb, fj = b["in_m"].nonzero(as_tuple=True)
            X = H2.heur2_feats(b)[fb, fj]
            X = torch.nan_to_num(X, nan=0.0, posinf=6e4, neginf=-6e4).clamp(-6e4, 6e4).half().cpu().numpy()
        assert len(X) == c.coff[e] - c.coff[s]
        if s == 0:
            assert list(H2.NAMES) == D.H2_NAMES, "порядок heur2.NAMES не совпадает с H2F/names.json"
        out[c.coff[s]:c.coff[e]] = X
        if (s // FEEDS) % 1000 == 0:
            print(f"{e:,}/{len(c):,} лент, {time.time() - t0:.0f} с", flush=True)
    out.flush()
    del out
    tmp.rename(dst)
    print(f"{dst}: {n:,} строк, {time.time() - t0:.0f} с", flush=True)
    (D.H2F_DIR / "names.json").write_text(json.dumps(D.H2_NAMES))


if __name__ == "__main__":
    main()
