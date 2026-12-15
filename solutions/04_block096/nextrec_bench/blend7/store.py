#! /usr/bin/env python3
"""Хранилище признаков для бустингов и отбора: все строки кэша -> float32 [строк кэша, 294] в data/cache/GBF/all_<кэш>.npy.

    python nextrec_bench/blend7/store.py [M val test]

Столбцы (имена — GBF/names.json): num(24), sim(13), heur(26), pack(28), heur2(202), cat(1, номер категории как число).
Строки идут в порядке строк кэша (coff), так что строки ленты i — all[coff[i]:coff[i+1]]. Считается на GPU по 256 лент."""
import json
import sys
import time

import numpy as np
import torch

from b7 import D, H2, BASE_NAMES, GBF, cache_tag

dev = "cuda"
FEEDS = 256


def build(c):
    path = GBF / f"all_{cache_tag(c)}.npy"
    if path.exists():
        print("уже есть", path, flush=True)
        return
    tmp = path.with_suffix(".tmp.npy")
    out = None
    t0 = time.time()
    for s in range(0, len(c), FEEDS):
        e = min(s + FEEDS, len(c))
        with torch.no_grad():
            b = D.gather(c, np.arange(s, e), dev)
            fb, fj = b["in_m"].nonzero(as_tuple=True)
            X = torch.cat([D.num_feats(b), D.sim_feats(b), D.heur_feats(b), D.pack_feats(b), H2.heur2_feats(b),
                           b["cat"].float()[..., None]], -1)[fb, fj]
        X = X.cpu().numpy().astype(np.float32)
        if out is None:
            out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(int(c.coff[-1]), X.shape[1]))
            names = BASE_NAMES + list(H2.NAMES) + ["cat"]
            assert len(names) == X.shape[1], (len(names), X.shape)
            (GBF / "names.json").write_text(json.dumps(names))
        assert len(X) == c.coff[e] - c.coff[s]
        out[c.coff[s]:c.coff[e]] = X
        if (s // FEEDS) % 200 == 0:
            print(f"{c.name} {e:,}/{len(c):,} лент, {time.time() - t0:.0f} с", flush=True)
    out.flush()
    del out
    tmp.rename(path)
    print(f"{path}: {time.time() - t0:.0f} с", flush=True)


if __name__ == "__main__":
    GBF.mkdir(parents=True, exist_ok=True)
    for name in (sys.argv[1:] or ["val", "test", "M"]):
        build(D.load_split("train", "M") if name == "M" else D.load_split(name))
