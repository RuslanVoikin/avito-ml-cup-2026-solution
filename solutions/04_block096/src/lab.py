"""Лаборатория Портала: живые запросы к плоским таблицам в памяти DuckDB.

Таблицы val / train / test загружаются один раз, затем внешний доступ закрывается: выражения пользователя
читают только эти таблицы и не могут обратиться к диску.
"""
import threading

import duckdb
import numpy as np

SPLITS = ("val", "train", "test")
NUM_BINS_MAX = 30


class LabError(ValueError):
    pass


def _check(expr):
    expr = (expr or "").strip()
    if ";" in expr or "--" in expr or "/*" in expr:
        raise LabError("выражение должно быть одним SQL-выражением, без ; и комментариев")
    return expr


class Lab:
    def __init__(self, flat_dir):
        self.flat = flat_dir
        self.con = None
        self.columns = {}
        self.lock = threading.Lock()
        self.ready = threading.Event()
        self.error = None

    def load(self):
        try:
            con = duckdb.connect()
            con.execute("SET threads=16")
            for s in SPLITS:
                con.execute(f"CREATE TABLE {s} AS SELECT * FROM read_parquet('{self.flat}/flat_{s}.parquet')")
                self.columns[s] = [(r[0], r[1]) for r in con.execute(f"DESCRIBE {s}").fetchall()]
            con.execute("SET enable_external_access=false")
            con.execute("SET lock_configuration=true")
            self.con = con
        except Exception as e:  # статус виден в /api/status
            self.error = str(e)
        finally:
            self.ready.set()

    def _cur(self):
        self.ready.wait()
        if self.error:
            raise LabError("таблицы не загрузились: " + self.error)
        return self.con.cursor()

    def _run(self, sql, params=None, timeout=90):
        cur = self._cur()
        timer = threading.Timer(timeout, cur.interrupt)
        timer.start()
        try:
            return cur.execute(sql, params or [])
        except duckdb.Error as e:
            raise LabError(str(e).split("\n")[0]) from e
        finally:
            timer.cancel()

    # ------------------------------------------------------------ срезы
    def slice(self, split="val", x="f1", y=None, bins=10, where=None):
        """Target rate и объём по бинам x (и опционально y). Числовое выражение бинируется по квантилям."""
        if split not in SPLITS:
            raise LabError("неизвестный сплит")
        x, y, where = _check(x), _check(y), _check(where)
        if not x:
            raise LabError("пустое выражение X")
        bins = max(2, min(int(bins), NUM_BINS_MAX))
        w = f"WHERE {where}" if where else ""
        has_t = split != "test"
        rate = "avg(target)" if has_t else "NULL"
        pos = "sum(target)" if has_t else "NULL"
        keys = [("xk", "xl", x)] + ([("yk", "yl", y)] if y else [])
        parts, group, order = [], [], []
        base = f"SELECT *, ({x}) AS __x" + (f", ({y}) AS __y" if y else "") + f" FROM {split} {w}"
        select = []
        for (k, l, _), col in zip(keys, ["__x", "__y"]):
            distinct = self._run(f"SELECT count(DISTINCT {col}) FROM ({base})").fetchone()[0]
            numeric = self._run(f"SELECT typeof({col}) FROM ({base}) LIMIT 1").fetchone()
            numeric = numeric and numeric[0] in ("FLOAT", "DOUBLE", "DECIMAL", "INTEGER", "BIGINT", "SMALLINT", "TINYINT", "HUGEINT", "UTINYINT", "UINTEGER", "USMALLINT", "UBIGINT")
            # целые коды с небольшим числом значений (категории, типы) показываем как есть
            typ = self._run(f"SELECT typeof({col}) FROM ({base}) LIMIT 1").fetchone()
            discrete = typ and typ[0] not in ("FLOAT", "DOUBLE", "DECIMAL") and distinct <= 60
            if numeric and distinct > bins and not discrete:
                parts.append(f"CASE WHEN {col} IS NULL THEN NULL ELSE ntile({bins}) OVER (PARTITION BY {col} IS NULL ORDER BY {col}) END AS {k}")
                select += [f"{k}", f"printf('%.4g … %.4g', min({col})::DOUBLE, max({col})::DOUBLE) AS {l}"]
            else:
                parts.append(f"{col} AS {k}")
                select += [f"{k}", f"CAST({k} AS VARCHAR) AS {l}"]
            group.append(k)
            order.append(k)
        sql = f"""SELECT {', '.join(select)}, count(*) AS n, {rate} AS rate, {pos} AS pos, count(DISTINCT feed_id) AS feeds
                  FROM (SELECT *, {', '.join(parts)} FROM ({base}))
                  GROUP BY {', '.join(group)} ORDER BY {', '.join(o + ' NULLS LAST' for o in order)} LIMIT 2000"""
        res = self._run(sql)
        cols = [d[0] for d in res.description]
        rows = [dict(zip(cols, r)) for r in res.fetchall()]
        total = self._run(f"SELECT count(*), {rate}, {pos} FROM {split} {w}").fetchone()
        return {"rows": rows, "total": {"n": total[0], "rate": total[1], "pos": total[2]}, "two_d": bool(y)}

    # ------------------------------------------------------------ скорер
    def score(self, expr, where=None, against="score_e004", seed=0):
        """NDCG скора-выражения на val и парное сравнение с базовой моделью (бутстреп по лентам)."""
        expr, where = _check(expr), _check(where)
        if not expr:
            raise LabError("пустое выражение")
        if against not in ("score_e004", "score_e006", "f1", "dot"):
            raise LabError("неизвестная база")
        w = f"WHERE {where}" if where else ""
        res = self._run(f"""SELECT feed_id, target, CAST(({expr}) AS DOUBLE) AS s, CAST({against} AS DOUBLE) AS b, n_cand
                            FROM val {w} ORDER BY feed_id""")
        a = res.fetchnumpy()
        for col in ("s", "b"):
            a[col] = np.asarray(np.ma.filled(a[col], np.nan), dtype=np.float64)
        feed, t = np.asarray(a["feed_id"]), np.asarray(a["target"], np.float64)
        if not len(feed):
            raise LabError("срез пуст")
        s, b = a["s"], a["b"]
        nulls = float(np.isnan(s).mean())
        rng = np.random.default_rng(seed)
        out = {"n_rows": int(len(feed)), "n_feeds": int(len(np.unique(feed))), "null_share": nulls}
        # официальное правило: при равных скорах негативы выше
        ms = ndcg_per_feed(feed, s, t)
        mb = ndcg_per_feed(feed, b, t)
        out.update(ndcg=float(ms.mean()), base=float(mb.mean()), against=against)
        out["ndcg_random_ties"] = float(ndcg_per_feed(feed, s, t, rng).mean())
        d = ms - mb
        boot = rng.integers(0, len(d), (1000, len(d)))
        means = d[boot].mean(1)
        out["diff"] = float(d.mean())
        out["ci"] = [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]
        out["ndcg30"] = float(ndcg_per_feed(feed, s, t, None, 30).mean())
        out["ndcg10"] = float(ndcg_per_feed(feed, s, t, None, 10).mean())
        out["ties"] = float(1 - len(np.unique(np.c_[feed, np.nan_to_num(s, nan=-1e30)], axis=0)) / len(feed))
        # по размеру ленты
        sizes = np.asarray(a["n_cand"])[_starts(feed)]
        edges = [(0, 20), (20, 50), (50, 100), (100, 200), (200, 10000)]
        out["by_size"] = [{"label": f"{lo}–{hi - 1}" if hi < 10000 else f"{lo}+", "feeds": int(((sizes >= lo) & (sizes < hi)).sum()),
                           "ndcg": float(ms[(sizes >= lo) & (sizes < hi)].mean()) if ((sizes >= lo) & (sizes < hi)).any() else None,
                           "base": float(mb[(sizes >= lo) & (sizes < hi)].mean()) if ((sizes >= lo) & (sizes < hi)).any() else None}
                          for lo, hi in edges]
        out["warning"] = "скор с пропусками: пропуск идёт в конец ленты" if nulls > 0 else None
        return out

    # ------------------------------------------------------------ лента
    def feed_rows(self, split, feed_id):
        res = self._run(f"SELECT * FROM {split} WHERE feed_id = ?", [feed_id])
        cols = [d[0] for d in res.description]
        return [dict(zip(cols, r)) for r in res.fetchall()]

    def random_feed(self, split, where=None, seed=None):
        where = _check(where)
        w = f"WHERE {where}" if where else ""
        res = self._run(f"SELECT feed_id FROM (SELECT DISTINCT feed_id FROM {split} {w}) ORDER BY hash(feed_id, ?) LIMIT 1",
                        [int(seed if seed is not None else np.random.default_rng().integers(1 << 30))]).fetchone()
        return res[0] if res else None


def _starts(feed):
    return np.r_[0, np.flatnonzero(feed[1:] != feed[:-1]) + 1]


def ndcg_per_feed(feed, score, target, rng=None, k=None):
    """NDCG по лентам: feed отсортирован; пропуски скора идут в конец, ничьи случайно (если rng), иначе негативы выше."""
    n = len(feed)
    st = _starts(feed)
    fid = np.zeros(n, np.int64)
    fid[st[1:]] = 1
    fid = np.cumsum(fid)
    s = np.where(np.isnan(score), -np.inf, score)
    tb = rng.random(n) if rng is not None else target
    order = np.lexsort((tb, -s, fid))
    t = target[order]
    rank = np.arange(n) - st[fid]
    disc = 1.0 / np.log2(rank + 2.0)
    if k is not None:
        disc = np.where(rank < k, disc, 0.0)
    dcg = np.bincount(fid, t * disc, len(st))
    ideal_t = target[np.lexsort((-target, fid))]
    idcg = np.bincount(fid, ideal_t * disc, len(st))
    return np.where(idcg > 0, dcg / np.maximum(idcg, 1e-12), 1.0)


def auc_per_feed(feed, score, target):
    """Средний AUC внутри лент (ленты без обоих классов пропускаются)."""
    st = _starts(feed)
    en = np.r_[st[1:], len(feed)]
    res = []
    for a, b in zip(st, en):
        t = target[a:b]
        np_ = int(t.sum())
        if np_ == 0 or np_ == b - a:
            continue
        s = score[a:b]
        s = np.where(np.isnan(s), np.nanmin(s) - 1 if np.isfinite(s).any() else 0, s)
        order = np.argsort(s, kind="stable")
        r = np.empty(b - a)
        r[order] = np.arange(1, b - a + 1)
        # средние ранги для ничьих
        ss = s[order]
        i = 0
        while i < len(ss):
            j = i
            while j + 1 < len(ss) and ss[j + 1] == ss[i]:
                j += 1
            if j > i:
                r[order[i:j + 1]] = (i + j + 2) / 2
            i = j + 1
        res.append((r[t == 1].sum() - np_ * (np_ + 1) / 2) / (np_ * (b - a - np_)))
    return float(np.mean(res)) if res else None
