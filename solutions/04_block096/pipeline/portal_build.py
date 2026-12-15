"""Плоские таблицы кандидатов с сигналами в data/cache/portal (копия portal/build.py исследования, только стадии full и flat).

    python -I pipeline/portal_build.py --stage full    # полные агрегаты по train/val/test (DuckDB)
    python -I pipeline/portal_build.py --stage flat    # кандидаты с сигналами: val, test, 2% лент train

Train целиком (245M строк) в плоском виде не держим: полные агрегаты считает DuckDB прямо по parquet,
а всё, что требует строк кандидатов, идёт по выборке 2% лент (feed_id по хешу).
Скоры бейзлайнов (score_E004, score_E006) добавляются, только если их предсказания есть в runs/; конвейер их не использует.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import duckdb  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from src.common import DATA, RUNS, item_embeddings  # noqa: E402

FLAT = ROOT / "data" / "cache" / "portal"
SPLITS = ("train", "val", "test")
TRAIN_SAMPLE_MOD = 50  # 1/50 = 2% лент train
EVENT_TYPES = range(1, 11)
BASELINES = {"e004": "004_neural_baseline", "e006": "006_catboost_baseline_600k"}
F_COLS = ["f1", "f2", "f3", "f4", "f5"]


def glob(split):
    return str(DATA / split / "impressions" / "*.parquet")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def duck(mem="90GB"):
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{mem}'; SET threads=22; SET preserve_insertion_order=false;")
    con.execute(f"SET temp_directory='{FLAT / 'duck_tmp'}';")
    return con


# ---------------------------------------------------------------- полные агрегаты
def stage_full():
    """Таблицы по всем строкам: ленты, айтемы, пользователи, позиции, категории, история."""
    FLAT.mkdir(parents=True, exist_ok=True)
    con = duck()
    for split in SPLITS:
        t0 = time.time()
        has_t = split != "test"
        tgt = "target" if has_t else "list_transform(item_id, lambda x: NULL::TINYINT)"
        npos = "list_sum(target)" if has_t else "NULL::INT"
        src = f"read_parquet('{glob(split)}')"
        con.execute(f"""COPY (SELECT feed_id, timestamp AS ts, user_id, len(item_id) AS n, {npos} AS npos,
                len(history__item_id) AS hlen, len(list_distinct(category_id)) AS ncats,
                {'list_min(pos) AS pmin, list_max(pos) AS pmax,' if split == 'train' else ''}
                list_sum(list_transform(user_embedding, lambda x: abs(x::INT))) = 0 AS user_zero,
                len(list_filter(item_id__embedding_idx, lambda x: x < 0)) AS n_noemb
            FROM {src}) TO '{FLAT}/feeds_{split}.parquet' (FORMAT parquet, COMPRESSION zstd)""")
        log(split, "feeds", round(time.time() - t0))
        con.execute(f"""CREATE OR REPLACE TEMP VIEW cand AS
            SELECT feed_id, timestamp AS ts, user_id, unnest(item_id) AS item, unnest(category_id) AS cat,
                   unnest({tgt}) AS t, unnest(item_id__embedding_idx) AS eidx
                   {', unnest(pos) AS p' if split == 'train' else ''}
            FROM {src}""")
        con.execute(f"""COPY (SELECT item AS item_id, count(*) AS impr, sum(t) AS pos, any_value(cat) AS cat,
                min(ts) AS first_ts, max(ts) AS last_ts, count(DISTINCT cat) AS n_cat, max(eidx) AS eidx
            FROM cand GROUP BY 1) TO '{FLAT}/items_{split}.parquet' (FORMAT parquet, COMPRESSION zstd)""")
        log(split, "items", round(time.time() - t0))
        con.execute(f"""COPY (SELECT cat, count(*) AS n, sum(t) AS pos, count(DISTINCT feed_id) AS feeds
            FROM cand GROUP BY 1) TO '{FLAT}/cats_{split}.parquet' (FORMAT parquet)""")
        if split == "train":
            con.execute(f"""COPY (SELECT p, count(*) AS n, sum(t) AS pos FROM cand GROUP BY 1)
                TO '{FLAT}/pos_curve.parquet' (FORMAT parquet)""")
            con.execute(f"""COPY (SELECT cat, least(p, 60) AS p, count(*) AS n, sum(t) AS pos FROM cand GROUP BY 1, 2)
                TO '{FLAT}/pos_cat.parquet' (FORMAT parquet)""")
        log(split, "cats/pos", round(time.time() - t0))
        con.execute(f"""CREATE OR REPLACE TEMP VIEW hist AS
            SELECT user_id, unnest(history__item_id) AS item, unnest(history__event_type) AS ev,
                   unnest(history__event_source) AS src, unnest(history__category_id) AS cat,
                   unnest(range(len(history__item_id))) AS i
            FROM {src}""")
        con.execute(f"""COPY (SELECT item AS item_id, ev, count(*) AS n FROM hist GROUP BY 1, 2)
            TO '{FLAT}/hist_items_{split}.parquet' (FORMAT parquet, COMPRESSION zstd)""")
        con.execute(f"""COPY (SELECT ev, src, cat, count(*) AS n FROM hist GROUP BY 1, 2, 3)
            TO '{FLAT}/hist_mix_{split}.parquet' (FORMAT parquet)""")
        con.execute(f"""COPY (SELECT ev, least(i // 8, 31) AS ib, count(*) AS n FROM hist GROUP BY 1, 2)
            TO '{FLAT}/hist_recency_{split}.parquet' (FORMAT parquet)""")
        log(split, "history", round(time.time() - t0))
    con.close()


# ---------------------------------------------------------------- плоские таблицы с сигналами
def _feed_signals(batch):
    """Сигналы кандидатов одной пачки лент (выполняется в процессе-воркере)."""
    rows, split = batch
    E = item_embeddings(split)
    out = {k: [] for k in _signal_names()}
    for r in rows:
        idx = np.asarray(r["item_id__embedding_idx"], dtype=np.int64)
        n = len(idx)
        C = np.zeros((n, 128), np.float32)
        m = idx >= 0
        C[m] = E[idx[m]].astype(np.float32)
        C /= np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-6)
        u = np.asarray(r["user_embedding"], np.float32)
        un = np.linalg.norm(u)
        out["dot"].append(C @ (u / un) if un > 0 else np.full(n, np.nan, np.float32))

        cats = np.asarray(r["category_id"], np.int16)
        vals, inv, cnt = np.unique(cats, return_inverse=True, return_counts=True)
        out["cat_share_feed"].append((cnt / n)[inv].astype(np.float32))

        hidx = np.asarray(r["history__item_id__embedding_idx"], dtype=np.int64)
        h = len(hidx)
        nan = np.full(n, np.nan, np.float32)
        if h == 0:
            for k in out:
                if k not in ("dot", "cat_share_feed"):
                    out[k].append(nan)
            continue
        H = np.zeros((h, 128), np.float32)
        hm = hidx >= 0
        H[hm] = E[hidx[hm]].astype(np.float32)
        H /= np.maximum(np.linalg.norm(H, axis=1, keepdims=True), 1e-6)
        S = C @ H.T
        hc = np.asarray(r["history__category_id"], np.int16)
        ev = np.array([0 if x is None else x for x in r["history__event_type"]], np.int8)

        out["sim_mean"].append(S.mean(1))
        out["sim_last1"].append(S[:, 0])
        out["sim_last5"].append(S[:, :5].mean(1))
        out["sim_last20"].append(S[:, :20].mean(1))
        w = 0.95 ** np.arange(h, dtype=np.float32)
        out["sim_exp"].append(S @ (w / w.sum()))
        out["sim_max"].append(S.max(1))
        k = min(5, h)
        out["sim_top5"].append(np.partition(S, h - k, axis=1)[:, h - k:].mean(1))
        for t in EVENT_TYPES:
            mask = ev == t
            out[f"sim_ev{t}"].append(S[:, mask].mean(1) if mask.any() else nan)

        same = hc[None, :] == cats[:, None]
        nsame = same.sum(1)
        out["cat_share"].append((nsame / h).astype(np.float32))
        out["cat_share20"].append(same[:, :20].mean(1).astype(np.float32))
        first = np.where(nsame > 0, same.argmax(1), 999)
        out["cat_recency"].append((1.0 / (1 + first)).astype(np.float32) * (nsame > 0))
        with np.errstate(invalid="ignore", divide="ignore"):
            out["sim_samecat"].append(((S * same).sum(1) / nsame).astype(np.float32))
        out["sim_samecat_max"].append(np.where(nsame > 0, (S * same - (~same) * 2).max(1), np.nan).astype(np.float32))
        for t in EVENT_TYPES:
            mask = ev == t
            out[f"cat_share_ev{t}"].append(same[:, mask].mean(1).astype(np.float32) if mask.any() else nan)
    return {k: np.concatenate(v) if v else np.zeros(0, np.float32) for k, v in out.items()}


def _signal_names():
    return ["dot", "cat_share_feed", "sim_mean", "sim_last1", "sim_last5", "sim_last20", "sim_exp", "sim_max", "sim_top5",
            *[f"sim_ev{t}" for t in EVENT_TYPES], "cat_share", "cat_share20", "cat_recency", "sim_samecat", "sim_samecat_max",
            *[f"cat_share_ev{t}" for t in EVENT_TYPES]]


def stage_flat():
    from joblib import Parallel, delayed

    items_tr = pl.read_parquet(FLAT / "items_train.parquet").select("item_id", tr_impr="impr", tr_pos="pos", item_first_ts="first_ts")
    hist = {s: pl.read_parquet(FLAT / f"hist_items_{s}.parquet") for s in SPLITS}
    hist_tr = hist["train"].group_by("item_id").agg(hist_train=pl.col("n").sum())

    for split in SPLITS:
        t0 = time.time()
        lf = pl.scan_parquet(glob(split))
        if split == "train":
            lf = lf.filter(pl.col("feed_id").hash(seed=42) % TRAIN_SAMPLE_MOD == 0)
        df = lf.collect(engine="streaming").sort("feed_id")
        log(split, "read", df.shape, round(time.time() - t0))
        df.select("feed_id", "timestamp", "user_id", "history__item_id", "history__category_id", "history__event_type", "history__event_source") \
            .write_parquet(FLAT / f"history_{split}.parquet", compression="zstd", row_group_size=2000)

        cols = ["feed_id", "timestamp", "user_id", "item_id", "category_id", *F_COLS, "item_id__embedding_idx"]
        expl = ["item_id", "category_id", *F_COLS, "item_id__embedding_idx"]
        if split != "test":
            cols.append("target"); expl.append("target")
        if split == "train":
            cols.append("pos"); expl.append("pos")
        hlen = df["history__item_id"].list.len()
        flat = df.select(cols).with_columns(hlen.alias("hlen")).explode(expl, empty_as_null=True)

        need = ["item_id__embedding_idx", "user_embedding", "category_id", "history__item_id__embedding_idx", "history__category_id", "history__event_type"]
        rows = df.select(need).to_dicts()
        chunks = [(rows[i:i + 400], split) for i in range(0, len(rows), 400)]
        res = Parallel(n_jobs=22, backend="loky", batch_size=1)(delayed(_feed_signals)(c) for c in chunks)
        del rows, chunks
        for k in _signal_names():
            flat = flat.with_columns(pl.Series(k, np.concatenate([r[k] for r in res]), dtype=pl.Float32))
        log(split, "signals", round(time.time() - t0))

        same_hist = hist[split].group_by("item_id").agg(hist_same=pl.col("n").sum())
        same_cand = pl.read_parquet(FLAT / f"items_{split}.parquet").select("item_id", cand_same="impr")
        flat = (flat.join(items_tr, on="item_id", how="left").join(hist_tr, on="item_id", how="left")
                .join(same_hist, on="item_id", how="left").join(same_cand, on="item_id", how="left"))
        flat = flat.with_columns(
            pl.col("tr_impr").fill_null(0), pl.col("tr_pos").fill_null(0),
            pl.col("hist_train").fill_null(0), pl.col("hist_same").fill_null(0),
            (pl.col("item_id__embedding_idx") < 0).cast(pl.Int8).alias("emb_missing"),
            ((pl.col("timestamp") - pl.col("item_first_ts")).cast(pl.Float32) / 86400).alias("item_age_days"),
            pl.len().over("feed_id").alias("n_cand"),
            pl.col("category_id").n_unique().over("feed_id").alias("n_cats"),
        )
        if split != "test":
            flat = flat.with_columns(pl.col("target").sum().over("feed_id").alias("n_pos"))
        if split == "train":
            # в train счётчики айтема содержат саму строку — вычитаем её
            flat = flat.with_columns((pl.col("tr_impr") - 1).alias("tr_impr"), (pl.col("tr_pos") - pl.col("target")).alias("tr_pos"))
        flat = flat.with_columns(((pl.col("tr_pos") + 0.3) / (pl.col("tr_impr") + 15)).cast(pl.Float32).alias("tr_ctr"))
        if split != "train":
            for name, run in BASELINES.items():
                p = RUNS / run / f"{'val' if split == 'val' else 'test'}_pred.parquet"
                if not p.exists():
                    continue
                sc = pl.read_parquet(p).select("feed_id", "item_id", pl.col("score").cast(pl.Float32).alias(f"score_{name}"))
                flat = flat.join(sc, on=["feed_id", "item_id"], how="left")
        # NaN -> null: иначе агрегаты и сортировки считают NaN значением
        flat = flat.with_columns(pl.col(pl.Float32, pl.Float64).fill_nan(None)).sort("feed_id")
        flat.write_parquet(FLAT / f"flat_{split}.parquet", compression="zstd")
        log(split, "flat", flat.shape, round(time.time() - t0))
        del df, flat, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["full", "flat"], required=True)
    args = ap.parse_args()
    {"full": stage_full, "flat": stage_flat}[args.stage]()


if __name__ == "__main__":
    main()
