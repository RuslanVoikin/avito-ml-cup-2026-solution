"""Per-candidate features computed from a converted split (see avito.io)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
from numba import njit, prange

from avito.io import FLOAT_FEATURES, Split

EVENT_TYPES = range(1, 11)
USER_SIM = ["u_dot", "u_cos", "emb_missing"]
HIST_SIM = [
    "hs_max",  # max cosine to any history item
    "hs_mean",
    "hs_top5",  # mean of the 5 largest cosines
    "hs_max10",  # max over the 10 most recent events
    "hs_max50",
    "hs_wmean",  # recency-weighted mean, weight 0.97 ** event_index
    "hs_centroid",  # cosine to the mean history vector
    "hs_cnt80",  # number of history items with cosine > 0.8
    "hs_cnt90",
    "hs_best_k",  # recency index of the most similar event
    "hs_best_etype",  # event type of the most similar event
    *[f"hs_max_et{t}" for t in EVENT_TYPES],
    "hs_max1",  # cosine to the newest event
    "hs_max3",
    "hs_max5",
    "hs_max20",
    "hs_dmax90",  # max of positive cosine * 0.9 ** event_index
    "hs_dmax97",
    "hs_first70",  # recency index of the newest event with cosine > 0.7
    "hs_first80",
    "hs_first90",
]
CATEGORY = [
    "cat_cnt",  # history events in the candidate's category
    "cat_share",
    "cat_first",  # recency index of the newest event in the category
    "cat_rank",  # how many categories are more frequent in the history
    *[f"cat_cnt_et{t}" for t in EVENT_TYPES],
    "cat_cnt10",  # events in the category among the 10 newest
    "cat_cnt50",
    *[f"cat_first_et{t}" for t in EVENT_TYPES],  # recency of the newest event of type t in the category
]
FEED = ["n_cand", "hist_len", "hist_emb_len", "anon", "hour", "dow"]
RELATIVE = [
    *FLOAT_FEATURES, "u_dot", "u_cos", "hs_max", "hs_mean", "hs_top5", "hs_wmean", "hs_centroid", "cat_share",
    "hs_max10", "hs_dmax90", "hs_dmax97",
]
CATEGORICAL = ["cat"]

DECAY = (0.97 ** np.arange(256)).astype(np.float32)
DECAY90 = (0.9 ** np.arange(256)).astype(np.float32)


@njit(parallel=True, cache=True)
def _similarity_kernel(
    cand_off, hist_off, cand_emb, hist_emb, hist_etype, emb, inv_norm, user_emb, decay, decay90, out_user, out_hist
):
    for f in prange(len(cand_off) - 1):
        c0 = cand_off[f]
        m = cand_off[f + 1] - c0
        h0 = hist_off[f]
        h = hist_off[f + 1] - h0

        user = np.empty(128, np.float32)
        for d in range(128):
            user[d] = user_emb[f, d]
        user_norm = np.sqrt(np.sum(user * user))
        cand = np.zeros((m, 128), np.float32)
        for i in range(m):
            e = cand_emb[c0 + i]
            if e < 0:
                out_user[c0 + i, 0] = 0.0
                out_user[c0 + i, 1] = 0.0
                out_user[c0 + i, 2] = 1.0
                continue
            dot = 0.0
            for d in range(128):
                x = np.float32(emb[e, d])
                cand[i, d] = x * inv_norm[e]
                dot += x * user[d]
            out_user[c0 + i, 0] = dot
            out_user[c0 + i, 1] = dot * inv_norm[e] / user_norm if user_norm > 0 else 0.0
            out_user[c0 + i, 2] = 0.0

        valid = 0
        for j in range(h):
            if hist_emb[h0 + j] >= 0:
                valid += 1
        if valid == 0:
            out_hist[c0 : c0 + m, :] = np.nan
            continue
        hist = np.zeros((128, valid), np.float32)
        index = np.empty(valid, np.int64)
        etype = np.empty(valid, np.int64)
        centroid = np.zeros(128, np.float32)
        v = 0
        for j in range(h):
            e = hist_emb[h0 + j]
            if e >= 0:
                for d in range(128):
                    x = np.float32(emb[e, d]) * inv_norm[e]
                    hist[d, v] = x
                    centroid[d] += x
                index[v] = j
                etype[v] = hist_etype[h0 + j]
                v += 1
        centroid_norm = np.sqrt(np.sum(centroid * centroid))
        sims = np.dot(cand, hist)

        for i in range(m):
            row = c0 + i
            if cand_emb[row] < 0:
                out_hist[row, :] = np.nan
                continue
            best, best_k, best_et = -2.0, -1, -1
            total, weighted, weights = 0.0, 0.0, 0.0
            max10, max50, cnt80, cnt90 = -2.0, -2.0, 0, 0
            max1, max3, max5, max20, dmax90, dmax97 = -2.0, -2.0, -2.0, -2.0, 0.0, 0.0
            first70, first80, first90 = -1, -1, -1
            top = np.full(5, -2.0)
            et_max = np.full(11, -2.0)
            for v in range(valid):  # events go from newest to oldest
                x = sims[i, v]
                k = index[v]
                total += x
                weighted += decay[k] * x
                weights += decay[k]
                if x > best:
                    best, best_k, best_et = x, k, etype[v]
                if k < 1 and x > max1:
                    max1 = x
                if k < 3 and x > max3:
                    max3 = x
                if k < 5 and x > max5:
                    max5 = x
                if k < 10 and x > max10:
                    max10 = x
                if k < 20 and x > max20:
                    max20 = x
                if k < 50 and x > max50:
                    max50 = x
                if x > 0.0:
                    dmax90 = max(dmax90, x * decay90[k])
                    dmax97 = max(dmax97, x * decay[k])
                if x > 0.7 and first70 < 0:
                    first70 = k
                if x > 0.8:
                    cnt80 += 1
                    if first80 < 0:
                        first80 = k
                if x > 0.9:
                    cnt90 += 1
                    if first90 < 0:
                        first90 = k
                if x > et_max[etype[v]]:
                    et_max[etype[v]] = x
                if x > top[4]:
                    p = 4
                    while p > 0 and top[p - 1] < x:
                        top[p] = top[p - 1]
                        p -= 1
                    top[p] = x
            n_top = min(valid, 5)
            out_hist[row, 0] = best
            out_hist[row, 1] = total / valid
            out_hist[row, 2] = np.sum(top[:n_top]) / n_top
            out_hist[row, 3] = max10 if max10 > -2.0 else np.nan
            out_hist[row, 4] = max50 if max50 > -2.0 else np.nan
            out_hist[row, 5] = weighted / weights
            out_hist[row, 6] = np.sum(cand[i] * centroid) / centroid_norm if centroid_norm > 0 else 0.0
            out_hist[row, 7] = cnt80
            out_hist[row, 8] = cnt90
            out_hist[row, 9] = best_k
            out_hist[row, 10] = best_et
            for t in range(1, 11):
                out_hist[row, 10 + t] = et_max[t] if et_max[t] > -2.0 else np.nan
            out_hist[row, 21] = max1 if max1 > -2.0 else np.nan
            out_hist[row, 22] = max3 if max3 > -2.0 else np.nan
            out_hist[row, 23] = max5 if max5 > -2.0 else np.nan
            out_hist[row, 24] = max20 if max20 > -2.0 else np.nan
            out_hist[row, 25] = dmax90
            out_hist[row, 26] = dmax97
            out_hist[row, 27] = first70 if first70 >= 0 else np.nan
            out_hist[row, 28] = first80 if first80 >= 0 else np.nan
            out_hist[row, 29] = first90 if first90 >= 0 else np.nan


@njit(parallel=True, cache=True)
def _category_kernel(cand_off, hist_off, cand_cat, hist_cat, hist_etype, out):
    for f in prange(len(cand_off) - 1):
        counts = np.zeros(64, np.float32)
        counts10 = np.zeros(64, np.float32)
        counts50 = np.zeros(64, np.float32)
        counts_et = np.zeros((11, 64), np.float32)
        first = np.full(64, -1, np.int64)
        first_et = np.full((11, 64), -1, np.int64)
        h0 = hist_off[f]
        h = hist_off[f + 1] - h0
        for j in range(h):
            c = hist_cat[h0 + j]
            t = hist_etype[h0 + j]
            counts[c] += 1
            counts_et[t, c] += 1
            if j < 10:
                counts10[c] += 1
            if j < 50:
                counts50[c] += 1
            if first[c] < 0:
                first[c] = j
            if first_et[t, c] < 0:
                first_et[t, c] = j
        for row in range(cand_off[f], cand_off[f + 1]):
            c = cand_cat[row]
            out[row, 0] = counts[c]
            out[row, 1] = counts[c] / h if h > 0 else 0.0
            out[row, 2] = first[c] if first[c] >= 0 else np.nan
            if counts[c] > 0:
                rank = 0
                for q in range(64):
                    if counts[q] > counts[c]:
                        rank += 1
                out[row, 3] = rank
            else:
                out[row, 3] = np.nan
            for t in range(1, 11):
                out[row, 3 + t] = counts_et[t, c]
                out[row, 15 + t] = first_et[t, c] if first_et[t, c] >= 0 else np.nan
            out[row, 14] = counts10[c]
            out[row, 15] = counts50[c]


def build_features(split: Split, chunk_feeds: int = 20_000) -> pl.DataFrame:
    """One row per candidate in split order: keys, label columns and all features.
    Feeds are processed in chunks to bound the memory of intermediate arrays."""
    frames = [
        _build_chunk(split, start, min(start + chunk_feeds, split.n_feeds))
        for start in range(0, split.n_feeds, chunk_feeds)
    ]
    return pl.concat(frames, rechunk=True)


def _build_chunk(split: Split, first: int, last: int) -> pl.DataFrame:
    cand_off = np.asarray(split.cand_off[first : last + 1])
    hist_off = np.asarray(split.hist_off[first : last + 1])
    rows = slice(int(cand_off[0]), int(cand_off[-1]))
    events = slice(int(hist_off[0]), int(hist_off[-1]))
    cand_off = cand_off - cand_off[0]
    hist_off = hist_off - hist_off[0]
    n = int(cand_off[-1])
    hist_emb = np.asarray(split.hist_emb[events])
    hist_etype = np.asarray(split.hist_etype[events]).astype(np.int64)
    cand_cat = np.asarray(split.cand_cat[rows])

    user = np.empty((n, len(USER_SIM)), np.float32)
    hist = np.empty((n, len(HIST_SIM)), np.float32)
    _similarity_kernel(
        cand_off, hist_off, np.asarray(split.cand_emb[rows]), hist_emb, hist_etype,
        np.asarray(split.emb), np.asarray(split.emb_inv_norm), np.asarray(split.user_emb[first:last]),
        DECAY, DECAY90, user, hist,
    )
    category = np.empty((n, len(CATEGORY)), np.float32)
    _category_kernel(
        cand_off, hist_off, cand_cat.astype(np.int64), np.asarray(split.hist_cat[events]).astype(np.int64),
        hist_etype, category,
    )

    sizes = np.diff(cand_off)
    hist_len = np.diff(hist_off)
    with_emb = np.concatenate([[0], np.cumsum(hist_emb >= 0)])
    hist_emb_len = with_emb[hist_off[1:]] - with_emb[hist_off[:-1]]
    msk = np.asarray(split.timestamp[first:last], dtype=np.int64) + 3 * 3600
    feed_level = {
        "n_cand": sizes,
        "hist_len": hist_len,
        "hist_emb_len": hist_emb_len,
        "anon": np.asarray(split.user_id[first:last]) == 0,
        "hour": (msk // 3600) % 24,
        "dow": (msk // 86400 + 3) % 7,  # 1970-01-01 was a Thursday; 0 = Monday
    }

    columns = {
        "feed": np.repeat(np.arange(first, last, dtype=np.int32), sizes),
        "feed_id": np.repeat(np.asarray(split.feed_id[first:last]), sizes),
        "item_id": np.asarray(split.cand_item[rows]),
    }
    if split.has("cand_target"):
        columns["target"] = np.asarray(split.cand_target[rows])
    if split.has("cand_pos"):
        columns["pos"] = np.asarray(split.cand_pos[rows])
    columns["cat"] = cand_cat
    cand_f = np.asarray(split.cand_f[rows])
    columns |= {name: cand_f[:, i] for i, name in enumerate(FLOAT_FEATURES)}
    columns |= {name: user[:, i] for i, name in enumerate(USER_SIM)}
    columns |= {name: hist[:, i] for i, name in enumerate(HIST_SIM)}
    columns |= {name: category[:, i] for i, name in enumerate(CATEGORY)}
    columns |= {name: np.repeat(np.asarray(values, dtype=np.float32), sizes) for name, values in feed_level.items()}
    frame = pl.DataFrame(columns)

    relative = []
    for name in RELATIVE:
        value = pl.col(name).fill_nan(None)
        relative.append((value.rank("average", descending=True).over("feed") / pl.col("n_cand")).cast(pl.Float32).alias(f"{name}_rk"))
        relative.append((value - value.mean().over("feed")).cast(pl.Float32).alias(f"{name}_dm"))
    return frame.with_columns(relative)


BASELINE_FEATURES = [*FLOAT_FEATURES, "u_dot", "u_cos", "emb_missing", "cat"]
FEATURE_VERSION = "v2"


NON_FEATURES = ("feed", "feed_id", "item_id", "target", "pos")


def feature_columns(frame: pl.DataFrame | list[str]) -> list[str]:
    columns = frame.columns if isinstance(frame, pl.DataFrame) else frame
    return [c for c in columns if c not in NON_FEATURES]


def features_file(split_path: Path | str, cache_dir: Path | str = "data/features") -> Path:
    """Parquet cache of the split's features; built on first use."""
    split_path = Path(split_path)
    cache = Path(cache_dir) / f"{split_path.name}_{FEATURE_VERSION}.parquet"
    if not cache.exists():
        frame = build_features(Split(split_path))
        cache.parent.mkdir(parents=True, exist_ok=True)
        frame.write_parquet(cache, compression="zstd")
    return cache


def load_features(
    split_path: Path | str, cache_dir: Path | str = "data/features", columns=None, max_feed=None, extra=()
) -> pl.DataFrame:
    """Read cached features, optionally only some columns and feeds with index < max_feed.
    `extra` names additional row-aligned feature files <split>_<name>.parquet (e.g. "c1")."""
    scan = pl.scan_parquet(features_file(split_path, cache_dir))
    if extra:
        name = Path(split_path).name
        scan = pl.concat([scan, *(pl.scan_parquet(Path(cache_dir) / f"{name}_{e}.parquet") for e in extra)], how="horizontal")
    if max_feed is not None:
        scan = scan.filter(pl.col("feed") < max_feed)
    if columns is not None:
        scan = scan.select(columns)
    return scan.collect()
