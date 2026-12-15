"""Candidate-level feature blocks with a per-file cache.

A block is a function that turns the feeds of one Parquet part into one row per candidate, in the
original order (parts sorted by name, feeds as stored, candidates as stored). Blocks of the same
part are therefore row-aligned and are joined side by side without keys.

    import features
    train = features.load("train", ["keys", "base"], size="S")
    val = features.load("val", ["keys", "base"])

Cache: $AVITO_CACHE/<block>-v<version>/<split>/<part>.parquet. Change the version when a block changes.
"""

import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

import validation

CACHE = Path(os.environ.get("AVITO_CACHE", "/data/avito-cache"))
SIZES = {"S": 64, "M": 192, "L": 512}  # train parts; parts are not ordered by time, so a prefix is a random sample of feeds
WORKERS = 8
BLOCKS = {}


def block(name: str, version: int, columns: list[str]):
    """Register a block: its cache version and the raw feed columns it reads (absent ones are skipped)."""

    def register(function):
        BLOCKS[name] = (version, columns, function)
        return function

    return register


def parts(split: str, size: str | None = None) -> list[Path]:
    files = sorted((validation.DATA / split / "impressions").glob("*.parquet"))
    return files[: SIZES[size]] if split == "train" and size else files


def item_embeddings(split: str) -> np.memmap:
    folder = validation.DATA / split / "item_embeddings"
    meta = json.loads((folder / "data.meta").read_text())
    return np.memmap(folder / "data.memmap", mode="r", dtype=meta["dtype"], shape=tuple(meta["shape"]), order=meta["order"])


def gather(embeddings: np.memmap, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Item vectors as float32 and the missing mask; index -1 means no vector and gives zeros."""
    missing = indices < 0
    vectors = embeddings[np.where(missing, 0, indices)].astype(np.float32)
    vectors[missing] = 0
    return vectors, missing


@block("keys", 1, ["feed_id", "timestamp", "user_id", "item_id", "target", "pos"])
def keys(feeds: pl.DataFrame, split: str) -> pl.DataFrame:
    lists = [name for name in ("item_id", "target", "pos") if name in feeds.columns]
    return feeds.explode(lists)


@block("base", 1, ["category_id", "f1", "f2", "f3", "f4", "f5", "item_id__embedding_idx", "user_embedding"])
def base(feeds: pl.DataFrame, split: str) -> pl.DataFrame:
    """The nine features of the organizers' CatBoost baseline."""
    lists = ["category_id", "f1", "f2", "f3", "f4", "f5", "item_id__embedding_idx"]
    sizes = feeds["category_id"].list.len().to_numpy()
    rows = feeds.select(lists).explode(lists)
    items, missing = gather(item_embeddings(split), rows["item_id__embedding_idx"].to_numpy())
    users = np.repeat(np.stack(feeds["user_embedding"].to_numpy()).astype(np.float32), sizes, axis=0)
    dot = np.einsum("ij,ij->i", items, users)
    norm = np.linalg.norm(items, axis=1) * np.linalg.norm(users, axis=1)
    cosine = np.divide(dot, norm, out=np.zeros_like(dot), where=norm > 0)
    return rows.drop("item_id__embedding_idx").with_columns(
        pl.Series("embedding_dot", dot),
        pl.Series("embedding_cosine", cosine),
        pl.Series("embedding_missing", missing.astype(np.float32)),
    )


HISTORY_TYPES = [1, 2, 3, 4]  # the four most frequent event types; type 1 carries most of the signal (EDA.md)


@block("hist", 1, ["item_id", "category_id", "item_id__embedding_idx", "history__category_id", "history__event_type", "history__item_id__embedding_idx"])
def hist(feeds: pl.DataFrame, split: str) -> pl.DataFrame:
    """Similarity of a candidate to the items of the user history and the share of its category there.

    History goes from the newest event to the oldest, so "last N" is a prefix. Without history
    similarities are -1, shares 0 and recency 999.
    """
    embeddings = item_embeddings(split)
    names = ["sim_max_last10", "sim_mean_last10", "sim_max_last50", "sim_max", "sim_top5", "sim_mean", "sim_decay", "sim_max_same_cat"]
    names += [f"sim_max_type{kind}" for kind in HISTORY_TYPES] + ["cat_share", "cat_share_last20", "cat_recency", "cat_share_type1", "history_len"]
    columns = {name: [] for name in names}

    def unit(indices):
        vectors, _ = gather(embeddings, np.asarray(indices, dtype=np.int64))
        return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)

    for row in feeds.iter_rows(named=True):
        categories = np.asarray(row["category_id"], dtype=np.int64)
        seen_categories = np.asarray(row["history__category_id"], dtype=np.int64)
        kinds = np.asarray(row["history__event_type"], dtype=np.int64)
        count, length = len(categories), len(kinds)
        values = {name: np.full(count, -1.0, dtype=np.float32) for name in names if name.startswith("sim")}
        values.update(cat_share=np.zeros(count), cat_share_last20=np.zeros(count), cat_share_type1=np.zeros(count))
        values.update(cat_recency=np.full(count, 999.0), history_len=np.full(count, float(length)))
        if length:
            sims = unit(row["item_id__embedding_idx"]) @ unit(row["history__item_id__embedding_idx"]).T
            same = categories[:, None] == seen_categories[None, :]
            decay = 0.98 ** np.arange(length, dtype=np.float32)
            values.update(
                sim_max_last10=sims[:, :10].max(1),
                sim_mean_last10=sims[:, :10].mean(1),
                sim_max_last50=sims[:, :50].max(1),
                sim_max=sims.max(1),
                sim_top5=np.sort(sims, 1)[:, -5:].mean(1),
                sim_mean=sims.mean(1),
                sim_decay=(sims * decay).sum(1) / decay.sum(),
                sim_max_same_cat=np.where(same, sims, -1.0).max(1),
                cat_share=same.mean(1),
                cat_share_last20=same[:, :20].mean(1),
                cat_recency=np.where(same.any(1), same.argmax(1), 999.0),
                cat_share_type1=(same & (kinds == 1)[None, :]).mean(1),
            )
            for kind in HISTORY_TYPES:
                mask = kinds == kind
                if mask.any():
                    values[f"sim_max_type{kind}"] = sims[:, mask].max(1)
        for name in names:
            columns[name].append(values[name])
    return pl.DataFrame({name: np.concatenate(parts).astype(np.float32) for name, parts in columns.items()})


@block("hist2", 1, ["category_id", "item_id__embedding_idx", "history__item_id", "history__category_id", "history__event_type", "history__event_source", "history__item_id__embedding_idx"])
def hist2(feeds: pl.DataFrame, split: str) -> pl.DataFrame:
    """Second batch of history features: the very last events, how recent the nearest item is, repeated items, centroids, user profile.

    Same conventions as hist: newest event first; without history similarities are -1, counts and shares 0, recency 999.
    """
    embeddings = item_embeddings(split)
    sims_names = ["sim_last1", "sim_max_last3", "sim_mean_last3", "sim_top3", "sim_top10", "sim_max_repeated", "sim_max_rare_types", "sim_centroid_last10", "sim_centroid_same_cat"]
    sims_names += [f"sim_max_source{source}" for source in (0, 1, 2)] + ["sim_min", "sim_std"]
    other = ["sim_argmax_recency", "sim_share_above70", "sim_share_above85", "cat_is_last", "cat_share_last5", "cat_share_source1", "hist_unique_items", "hist_repeat_share", "hist_categories", "hist_type1_share", "hist_top_cat_share"]
    names = sims_names + other
    columns = {name: [] for name in names}

    def unit(vectors):
        return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-9)

    for row in feeds.iter_rows(named=True):
        categories = np.asarray(row["category_id"], dtype=np.int64)
        seen_categories = np.asarray(row["history__category_id"], dtype=np.int64)
        kinds = np.asarray(row["history__event_type"], dtype=np.int64)
        sources = np.asarray(row["history__event_source"], dtype=np.int64)
        seen_items = np.asarray(row["history__item_id"], dtype=np.int64)
        count, length = len(categories), len(kinds)
        values = {name: np.full(count, -1.0, dtype=np.float32) for name in sims_names}
        values.update({name: np.zeros(count, dtype=np.float32) for name in other})
        values["sim_argmax_recency"] = np.full(count, 999.0, dtype=np.float32)
        if length:
            candidates = unit(gather(embeddings, np.asarray(row["item_id__embedding_idx"], dtype=np.int64))[0])
            history = unit(gather(embeddings, np.asarray(row["history__item_id__embedding_idx"], dtype=np.int64))[0])
            sims = candidates @ history.T
            same = categories[:, None] == seen_categories[None, :]
            _, inverse, repeats = np.unique(seen_items, return_inverse=True, return_counts=True)
            repeated = repeats[inverse] >= 3
            ordered = np.sort(sims, 1)
            category_counts = np.bincount(seen_categories - seen_categories.min())
            # Centroid of the history items of the candidate's own category.
            sums = same.astype(np.float32) @ history
            centroid_same = np.where(same.any(1), np.einsum("ij,ij->i", candidates, unit(sums)), -1.0)
            values.update(
                sim_last1=sims[:, 0],
                sim_max_last3=sims[:, :3].max(1),
                sim_mean_last3=sims[:, :3].mean(1),
                sim_top3=ordered[:, -3:].mean(1),
                sim_top10=ordered[:, -10:].mean(1),
                sim_centroid_last10=candidates @ unit(history[:10].mean(0)),
                sim_centroid_same_cat=centroid_same,
                sim_min=ordered[:, 0],
                sim_std=sims.std(1),
                sim_argmax_recency=sims.argmax(1),
                sim_share_above70=(sims > 0.7).mean(1),
                sim_share_above85=(sims > 0.85).mean(1),
                cat_is_last=same[:, 0],
                cat_share_last5=same[:, :5].mean(1),
                cat_share_source1=(same & (sources == 1)[None, :]).mean(1),
                hist_unique_items=np.full(count, len(repeats)),
                hist_repeat_share=np.full(count, repeated.mean()),
                hist_categories=np.full(count, np.count_nonzero(category_counts)),
                hist_type1_share=np.full(count, (kinds == 1).mean()),
                hist_top_cat_share=np.full(count, category_counts.max() / length),
            )
            masks = {"sim_max_repeated": repeated, "sim_max_rare_types": kinds >= 5}
            masks.update({f"sim_max_source{source}": sources == source for source in (0, 1, 2)})
            for name, mask in masks.items():
                if mask.any():
                    values[name] = sims[:, mask].max(1)
        for name in names:
            columns[name].append(values[name])
    return pl.DataFrame({name: np.concatenate(parts).astype(np.float32) for name, parts in columns.items()})


@block("feed", 1, ["feed_id", "category_id", "f1", "f2", "f3", "f4", "f5", "item_id__embedding_idx", "user_embedding"])
def feed(feeds: pl.DataFrame, split: str) -> pl.DataFrame:
    """A candidate against the other candidates of its feed: percentile, deviation from the feed mean, category share."""
    sizes = feeds["category_id"].list.len().to_numpy()
    rows = base(feeds.drop("feed_id"), split).with_columns(pl.Series("feed_id", np.repeat(feeds["feed_id"].to_numpy(), sizes)))
    size = pl.len().over("feed_id")
    result = [size.cast(pl.Float32).alias("feed_size"), (pl.len().over("feed_id", "category_id") / size).cast(pl.Float32).alias("feed_cat_share")]
    result.append(pl.col("category_id").n_unique().over("feed_id").cast(pl.Float32).alias("feed_categories"))
    for name in ["f1", "f2", "f3", "f4", "f5", "embedding_cosine"]:
        value = pl.col(name).cast(pl.Float32)
        result.append(((value.rank("average").over("feed_id") - 0.5) / size).cast(pl.Float32).alias(f"{name}_pct"))
        result.append((value - value.mean().over("feed_id")).alias(f"{name}_dev"))
        result.append(value.std().over("feed_id").fill_null(0).alias(f"{name}_feed_std"))
    result.append((pl.col("embedding_cosine") - pl.col("embedding_cosine").mean().over("feed_id", "category_id")).cast(pl.Float32).alias("embedding_cosine_dev_cat"))
    return rows.select(result)


def cache_path(name: str, split: str, part: Path) -> Path:
    return CACHE / f"{name}-v{BLOCKS[name][0]}" / split / part.name


def build(task: tuple[str, str, Path]) -> None:
    name, split, part = task
    _, columns, function = BLOCKS[name]
    available = pl.read_parquet_schema(part)
    feeds = pl.read_parquet(part, columns=[column for column in columns if column in available])
    target = cache_path(name, split, part)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(f".{os.getpid()}.tmp")
    function(feeds, split).write_parquet(temporary, compression="zstd")
    temporary.rename(target)


def ensure(split: str, names: list[str], size: str | None = None) -> None:
    """Build the missing cache files of the given blocks."""
    tasks = [(name, split, part) for name in names for part in parts(split, size) if not cache_path(name, split, part).exists()]
    if tasks:
        with ProcessPoolExecutor(WORKERS, mp_context=multiprocessing.get_context("spawn")) as pool:
            list(pool.map(build, tasks))


def load(split: str, names: list[str], size: str | None = None) -> pl.DataFrame:
    """All candidates of a split (or of a train size) with the columns of the given blocks."""
    ensure(split, names, size)
    frames = [pl.concat([pl.read_parquet(cache_path(name, split, part)) for part in parts(split, size)]) for name in names]
    if len({frame.height for frame in frames}) != 1:
        raise RuntimeError(f"blocks {names} of {split} have different row counts")
    return pl.concat(frames, how="horizontal")


def feature_columns(names: list[str], frame: pl.DataFrame) -> list[str]:
    """Model inputs: every loaded column except those of the keys block."""
    return [column for column in frame.columns if column not in BLOCKS["keys"][1]]
