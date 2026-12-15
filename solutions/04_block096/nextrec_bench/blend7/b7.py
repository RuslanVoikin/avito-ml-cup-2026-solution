"""Общее для блендинга blend7 (модуль b7): пути, выборки лент, загрузка признаков из хранилища GBF, NDCG."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / "src"))
import data as D  # noqa: E402

D.USE_PACK = True
import heur2 as H2  # noqa: E402
from lab import ndcg_per_feed  # noqa: E402

GBF = D.DROOT / "data/cache/GBF"  # хранилище признаков (store.py) и отобранные признаки (select_feats.py)
RUNS = D.DROOT / "runs/blend7"
HOLD = (2, 3, 4, 5)  # h250 отложенной выборки: ~13.7 тыс. лент M (2–4 — редкие значения, 5 — частое, как в train)
TUNE_FEEDS = 100_000  # лент train для отбора признаков и подбора гиперпараметров
FINAL_FEEDS = 300_000  # лент train для итоговых бустингов
BASE_NAMES = ([f"num{i}" for i in range(D.DENSE_DIMS["num"])] + [f"sim{i}" for i in range(13)] + [f"heur{i}" for i in range(D.N_HEUR)]
              + [f"pack{i}" for i in range(D.N_PACK * 2)])


def cache_tag(c):
    return f"{c.path.parent.name}_{c.path.name}"


def names():
    return json.loads((GBF / "names.json").read_text())


def selected():
    return json.loads((GBF / "selected.json").read_text())["features"]


def split_ids(tr, n_train, seed=0):
    """Ленты train (с позитивом и негативом, не holdout): n_train случайных, порядок сохранён; holdout — все с h250 из HOLD."""
    usable = (tr.npos > 0) & (tr.nneg > 0)
    hold = np.isin(tr.h250, HOLD)
    cand = np.flatnonzero(usable & ~hold)
    tid = np.sort(np.random.default_rng(seed).choice(cand, min(n_train, len(cand)), replace=False)) if n_train else cand
    return tid, np.flatnonzero(usable & hold)


def load(c, ids, cols=None, chunk=4000):
    """X [строк, len(cols)] float32, feed, item, y для лент ids из хранилища all_<кэш>.npy."""
    A = np.load(GBF / f"all_{cache_tag(c)}.npy", mmap_mode="r")
    nm = names()
    ci = np.arange(A.shape[1]) if cols is None else np.array([nm.index(n) for n in cols])
    n = int(c.mlen[ids].sum())
    X = np.empty((n, len(ci)), np.float32)
    pos = 0
    for s in range(0, len(ids), chunk):
        part = ids[s:s + chunk]
        r = c.rows(part)
        # подряд идущие ленты читаются срезом: в отсортированных ids это частый случай
        blk = np.asarray(A[r]) if len(r) else np.empty((0, A.shape[1]), np.float32)
        X[pos:pos + len(r)] = blk[:, ci]
        pos += len(r)
    f, it, y = c.flat_meta(ids)
    return X, f, it, y


def groups(f):
    st = np.r_[0, np.flatnonzero(f[1:] != f[:-1]) + 1]
    return np.diff(np.r_[st, len(f)])


def ndcg(f, s, y):
    return float(ndcg_per_feed(f, s, y).mean())
