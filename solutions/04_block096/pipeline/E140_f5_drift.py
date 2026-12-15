"""E140 (H41): изменение f5 объявления-кандидата между показом в текущей ленте и показами ДРУГИМ пользователям (пул показов val ∪ test).

f5 — живое свойство объявления, после target растёт чаще (E034). Показы объявления другим пользователям в лентах val ∪ test
(кандидаты flat_val ∪ flat_test, user_id ≠ свой; для user_id = 0 своя только лента).
Признаки строки (лента f, время t, пользователь u, объявление i, значение v = f5):
  dn  = f5(след. показ другому, ts > t) − v      — «после меня», может содержать мой клик
  dn2 = f5(второй след. показ другому) − f5(след.) — после меня, но без моего клика (обе точки уже после него)
  dp  = v − f5(пред. показ другому, ts < t)      — симметричная оценка «до меня»: вовлечённость других до моего показа
  dp2 = f5(пред.) − f5(пред-пред.)               — ещё раньше
  sl_all / sl_pre — наклон f5 по времени (в день) по всем показам другим / только до t (нужно ≥ 2 точки)
  + интервалы gn, gp (часы), число показов другим n_after, n_before.

  python -I pipeline/E140_f5_drift.py build   # data/cache/E140/f5_{val,test}.parquet
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "pipeline")]
from lab import ndcg_per_feed  # noqa: E402

ld = lambda n, f: (lambda s: (s.loader.exec_module(m := importlib.util.module_from_spec(s)), m)[1])(importlib.util.spec_from_file_location(n, ROOT / f))  # noqa: E731
P = ROOT / "data" / "cache" / "portal"
C = ROOT / "data" / "cache" / "E140"
OUT = ROOT / "runs" / "140_f5_drift"
H32 = ROOT / "runs" / "132_others"
FEATS = ["dn", "dn2", "dp", "dp2", "sl_all", "sl_pre"]


def build():
    C.mkdir(parents=True, exist_ok=True)
    cols = ["feed_id", "timestamp", "user_id", "item_id", "f5"]
    d = pl.concat([pl.read_parquet(P / f"flat_{s}.parquet", columns=cols).with_columns(pl.lit(s).alias("split")) for s in ("val", "test")])
    d = d.with_columns(pl.when(pl.col("user_id") > 0).then(pl.col("user_id").cast(pl.Int64)).otherwise(-pl.col("feed_id").cast(pl.Int64)).alias("uid"))
    d = d.sort("item_id", "timestamp", "feed_id")
    it, ts, uid, v = (d[c].to_numpy() for c in ("item_id", "timestamp", "uid", "f5"))
    ts = ts.astype(np.int64)
    v = v.astype(np.float64)
    n = len(d)
    gst = np.r_[0, np.flatnonzero(it[1:] != it[:-1]) + 1]
    gid = np.repeat(np.arange(len(gst)), np.diff(np.r_[gst, n]))
    gend = np.r_[gst[1:], n][gid]          # конец группы (искл.)
    gbeg = gst[gid]
    # композитный ключ (item, ts): позиция первого показа с ts > t и последнего с ts < t
    key = it.astype(np.int64) * (1 << 31) + (ts - ts.min())
    hi = np.searchsorted(key, key, "right")      # первый с ts > t (тот же item, если < gend)
    lo = np.searchsorted(key, key, "left") - 1   # последний с ts < t

    def walk(idx, step, bound_ok, k=1):
        """k-й показ другому пользователю в направлении step, начиная с idx; −1, если нет."""
        res = np.full(n, -1)
        cur = idx.copy()
        found = 0
        out = []
        for _ in range(k):
            r = np.full(n, -1)
            for _it in range(50):
                ok = bound_ok(cur)
                good = ok & (uid[np.clip(cur, 0, n - 1)] != uid)
                newly = good & (r < 0)
                r[newly] = cur[newly]
                move = ok & ~good & (r < 0)
                if not move.any():
                    break
                cur = np.where(move, cur + step, cur)
            out.append(r)
            cur = np.where(r >= 0, r + step, n + 10 if step > 0 else -10)
        return out

    nx1, nx2 = walk(hi, 1, lambda c: (c < gend) & (c >= 0), 2)
    pv1, pv2 = walk(lo, -1, lambda c: (c >= gbeg) & (c >= 0), 2)
    f = lambda a, b: np.where((a >= 0) & (b >= 0), v[np.maximum(a, 0)] - v[np.maximum(b, 0)], np.nan)  # noqa: E731
    me = np.arange(n)
    dn, dn2, dp, dp2 = f(nx1, me), f(nx2, nx1), f(me, pv1), f(pv1, pv2)
    gn = np.where(nx1 >= 0, (ts[np.maximum(nx1, 0)] - ts) / 3600.0, np.nan)
    gp = np.where(pv1 >= 0, (ts - ts[np.maximum(pv1, 0)]) / 3600.0, np.nan)
    # число показов другим до/после (по группе; свой пользователь почти всегда один показ на объявление)
    n_after = (gend - hi).astype(np.float64)
    n_before = (lo - gbeg + 1).astype(np.float64)
    # наклоны: по группе, все показы (кроме своего uid) и только до t — через суммы по группе
    td = (ts - ts.min()) / 86400.0
    def slope_group(mask_fn):
        sl = np.full(n, np.nan)
        # суммы по группе для всех строк, затем вычитаем свою строку и строки своего uid (почти всегда только своя)
        S = lambda x: np.add.reduceat(x, gst)[gid]  # noqa: E731
        return S
    S = slope_group(None)
    cnt, st_, sv, stt, stv = S(np.ones(n)), S(td), S(v), S(td * td), S(td * v)
    # всё кроме себя (своего uid в группе почти никогда нет второй раз — проверяется в отчёте)
    c1, a1, b1, aa1, ab1 = cnt - 1, st_ - td, sv - v, stt - td * td, stv - td * v
    den = aa1 - a1 * a1 / np.maximum(c1, 1)
    sl_all = np.where((c1 >= 2) & (den > 1e-9), (ab1 - a1 * b1 / np.maximum(c1, 1)) / np.maximum(den, 1e-12), np.nan)
    # только до t: кумулятивные суммы внутри группы до lo включительно
    def cum(x):
        cs = np.cumsum(x)
        base = np.where(gbeg > 0, cs[np.maximum(gbeg - 1, 0)], 0.0)
        return np.where(lo >= gbeg, cs[np.maximum(lo, 0)] - base, 0.0)
    c2, a2, b2, aa2, ab2 = cum(np.ones(n)), cum(td), cum(v), cum(td * td), cum(td * v)
    den2 = aa2 - a2 * a2 / np.maximum(c2, 1)
    sl_pre = np.where((c2 >= 2) & (den2 > 1e-9), (ab2 - a2 * b2 / np.maximum(c2, 1)) / np.maximum(den2, 1e-12), np.nan)
    same_uid_dup = d.group_by("item_id", "uid").len().filter(pl.col("len") > 1)["len"].sum()
    print("rows", n, "item groups", len(gst), "rows in (item,uid) dup", same_uid_dup, flush=True)
    out = d.select("feed_id", "item_id", "split", "f5").with_columns(
        [pl.Series(k, x) for k, x in dict(dn=dn, dn2=dn2, dp=dp, dp2=dp2, sl_all=sl_all, sl_pre=sl_pre, gn=gn, gp=gp,
                                           n_after=n_after, n_before=n_before).items()])
    for s in ("val", "test"):
        o = out.filter(pl.col("split") == s).drop("split")
        o.write_parquet(C / f"f5_{s}.parquet")
        print(s, o.shape, {k: round(float(o[k].is_not_nan().mean()), 4) for k in FEATS}, flush=True)


if __name__ == "__main__":
    {"build": build}[sys.argv[1]]()
