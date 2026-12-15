"""Train a feed transformer with attention to the user history; write val predictions (and a test submission).

    python train_nn.py --name nn-S --size S
    python train_nn.py --name nn-S-bce --size S --loss bce

Item vectors live on the GPU; for train S, val and test so does everything else and batches are cut there.
Larger train sizes keep the index tensors in RAM and cut batches in background threads.
GPU utilization is sampled during training and written to run.json (project rule: at least 85%).
The number of epochs is fixed, the last epoch is used: val stays a clean judge (see VALIDATION.md).
Output: runs/<name>/{val.parquet, model.pt, run.json[, submission.parquet]}.
"""

import json
import os
import math
import queue
import subprocess
import threading
import time
from pathlib import Path

import click
import numpy as np
import polars as pl
import torch
from torch import nn
from torch.nn import functional as F

import features
import repro
import validation

RUNS = Path(__file__).resolve().parent / "runs"
VERSION = 1
HISTORY = 256
FLOATS = ["f1", "f2", "f3", "f4", "f5"]
CANDIDATE = ["category_id", *FLOATS, "item_id__embedding_idx", "item_id"]
HISTORY_COLUMNS = ["history__item_id__embedding_idx", "history__category_id", "history__event_type", "history__event_source"]
SIMILARITY_FEATURES = 12
USER_STATS = 7
MEMORY_WIDTH, MEMORY_DROPOUT = 16, 0.3  # trainable item memory, see item_memory.py
SIDE_FILES = ("pf", "feednb", "feedn_", "embn_", "itemnb", "timen_", "timetrend", "nearnb", "ftgap", "itemctr", "splitsig", "hstats", "cattrend", "ag41", "aghist", "ag41l", "skip", "ag57", "nb8en", "teacher", "srcint", "hf", "te", "ret", "fviews")  # plan FN/EN/TN cache files: read through EXTRA_COLUMNS / NEIGH_SOURCE; "te" (TE1/TE2: te, tenb) also covers teacher* only
EXTRA_COLUMNS = ""  # FN1, EN2, TN2: comma-separated cache files whose columns follow the FF4 inputs (--extra-columns)
FUTURE_VARIANT = ""  # F7h: "h" reads futureh.npy (FF4 inputs with a horizon) in place of future.npy; Z4: "t" reads futuret.npy (FF4 + 4 time columns)
PRODUCERS = int(os.environ.get("AVITO_PRODUCERS", 4))  # background threads that cut batches when the data lives in RAM


def flat(column: pl.Series) -> np.ndarray:
    return column.explode().drop_nulls().to_numpy()


def padded(feeds: pl.DataFrame, name: str, lengths: np.ndarray, dtype) -> np.ndarray:
    """History column as [feeds, HISTORY], newest event first, zero padded."""
    values = flat(feeds[name])
    starts = np.repeat(np.cumsum(lengths) - lengths, lengths)
    column = np.arange(len(values)) - starts
    row = np.repeat(np.arange(len(lengths)), lengths)
    keep = column < HISTORY
    result = np.zeros((len(lengths), HISTORY), dtype=dtype)
    result[row[keep], column[keep]] = values[keep]
    return result


def arrays(parts: list[Path], labeled: bool) -> dict[str, np.ndarray]:
    """Arrays of several parts; item vectors are referenced by the raw index, -1 = no vector or padding."""
    columns = ["feed_id", "timestamp", "user_id", "user_embedding", *CANDIDATE, *HISTORY_COLUMNS] + (["target"] if labeled else [])
    columns += ["pos"] if "pos" in pl.read_parquet_schema(parts[0]) else []
    feeds = pl.concat([pl.read_parquet(part, columns=columns) for part in parts])
    lengths = feeds[HISTORY_COLUMNS[0]].list.len().to_numpy().astype(np.int64)
    data = {
        "feed_id": feeds["feed_id"].to_numpy(),
        "timestamp": feeds["timestamp"].to_numpy(),
        "sizes": feeds["item_id"].list.len().to_numpy().astype(np.int64),
        "user": np.stack(feeds["user_embedding"].to_numpy()).astype(np.int8),
        "item_id": flat(feeds["item_id"]),
        "unknown": (feeds["user_id"] == 0).to_numpy().astype(np.int8),
        "floats": np.stack([flat(feeds[name]) for name in FLOATS], axis=1).astype(np.float32),
        "category": flat(feeds["category_id"]).astype(np.int16),
        "history_length": np.minimum(lengths, HISTORY).astype(np.int16),
        "history_category": padded(feeds, "history__category_id", lengths, np.int16),
        "history_type": padded(feeds, "history__event_type", lengths, np.int8),
        "history_source": padded(feeds, "history__event_source", lengths, np.int8),
        "item": flat(feeds["item_id__embedding_idx"]).astype(np.int32),
        "history_item": padded(feeds, "history__item_id__embedding_idx", lengths, np.int32),
    }
    data["history_item"][np.arange(HISTORY)[None, :] >= data["history_length"][:, None]] = -1
    if labeled:
        data["target"] = flat(feeds["target"]).astype(np.int8)
    if "pos" in feeds.columns:
        data["pos"] = flat(feeds["pos"]).astype(np.int16)
    return data


def cache_folder(split: str, size: str | None) -> Path:
    return features.CACHE / f"nn-v{VERSION}" / (f"{split}-{size}" if split == "train" else split)


def prepare(split: str, size: str | None) -> dict[str, np.ndarray]:
    """Arrays of a split, cached as .npy files: candidates flat, history padded to HISTORY events.

    Item vectors: `item` and `history_item` index a table whose row 0 is "no vector". For val, test and
    train S the table is compact (only the vectors used) and cached; larger train sizes use every vector
    of the split, shifted by one, and the table is read from the memmap by `item_table`.
    """
    folder = cache_folder(split, size)
    if (folder / "done").exists():
        if not (folder / "unknown.npy").exists():  # added after the first caches were built
            users = pl.concat([pl.read_parquet(part, columns=["user_id"]) for part in features.parts(split, size)])["user_id"]
            np.save(folder / "unknown.npy", (users == 0).to_numpy().astype(np.int8))
        if split == "train" and not (folder / "pos.npy").exists():  # production position, train only
            positions = pl.concat([pl.read_parquet(part, columns=["pos"]) for part in features.parts(split, size)])["pos"]
            np.save(folder / "pos.npy", positions.explode().to_numpy().astype(np.int16))
        return {path.stem: np.load(path, mmap_mode="r" if HOST_TABLE else None) for path in folder.glob("*.npy")}
    parts = features.parts(split, size)
    chunks = [arrays(parts[start : start + 32], split != "test") for start in range(0, len(parts), 32)]
    data = {name: np.concatenate([chunk[name] for chunk in chunks]) for name in chunks[0]}
    del chunks
    data["offsets"] = np.insert(np.cumsum(data.pop("sizes")), 0, 0)
    if split == "train" and size != "S":
        data["item"] += 1
        data["history_item"] += 1
    else:
        count = len(data["item"])
        unique, inverse = np.unique(np.concatenate([[-1], data["item"], data["history_item"].ravel()]), return_inverse=True)
        embeddings = features.item_embeddings(split)
        table = np.zeros((len(unique), embeddings.shape[1]), dtype=np.int8)
        for start in range(1, len(unique), 1_000_000):
            table[start : start + 1_000_000] = embeddings[unique[start : start + 1_000_000]]
        data["table"] = table
        data["item"] = inverse[1 : 1 + count].astype(np.int32)
        data["history_item"] = inverse[1 + count :].reshape(-1, HISTORY).astype(np.int32)
    folder.mkdir(parents=True, exist_ok=True)
    for name, array in data.items():
        np.save(folder / f"{name}.npy", array)
    (folder / "done").touch()
    return data


def user_sample(size: str, fraction: float, seed: int, feed_id: np.ndarray) -> np.ndarray:
    """BG1 (30.11): True for the train feeds of a hashed `fraction` of the people (unknown users, id 0, by the feed id),
    a different sample for every seed - bagging by people. splitmix64 of the key and the seed, uniform in [0, 1)."""
    frame = pl.concat([pl.read_parquet(part, columns=["user_id", "feed_id"]) for part in features.parts("train", size)])
    assert np.array_equal(frame["feed_id"].to_numpy(), feed_id), "BG1: parquet parts and the train cache disagree on the feed order"
    key = np.where(frame["user_id"].to_numpy() != 0, frame["user_id"].to_numpy(), frame["feed_id"].to_numpy()).astype(np.uint64)
    with np.errstate(over="ignore"):
        x = key ^ (np.uint64(seed) * np.uint64(0x9E3779B97F4A7C15))
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))
    return (x >> np.uint64(11)).astype(np.float64) / 2.0**53 < fraction


def oof_folds(size: str) -> np.ndarray:
    """AG22n: fold (0 / 1) of every train feed by a hash of the user id; unknown users (0) by the feed id."""
    frame = pl.concat([pl.read_parquet(part, columns=["user_id", "feed_id"]) for part in features.parts("train", size)])
    key = np.where(frame["user_id"].to_numpy() != 0, frame["user_id"].to_numpy(), frame["feed_id"].to_numpy()).astype(np.uint64)
    return ((key * np.uint64(2654435761)) % np.uint64(2**32) % np.uint64(2)).astype(np.int8)


def item_table(split: str, data: dict[str, np.ndarray], device: str = "cuda") -> torch.Tensor:
    """Item vectors as int8 (on the GPU unless --host-table keeps a host split's table in RAM), row 0 = zeros."""
    if "table" in data:
        return torch.from_numpy(np.array(data.pop("table"))).to(device)
    embeddings = features.item_embeddings(split)
    table = torch.zeros((embeddings.shape[0] + 1, embeddings.shape[1]), dtype=torch.int8, device=device)
    for start in range(0, embeddings.shape[0], 4_000_000):
        table[start + 1 : start + 1 + 4_000_000] = torch.from_numpy(np.ascontiguousarray(embeddings[start : start + 4_000_000]))
    return table


COMPACT_TABLE = False  # --compact-table: a large train split keeps on the card only the vector rows it uses
QK_NORM = False  # --qk-norm (AR11), set in build()
# Reranker-architecture ideas (30.11, set in build() from the config; history attention only; all start as exact no-ops):
ATTN_MASS = False  # --attn-mass (DIN): log-sum-exp of the history attention logits per head (the softmax normaliser = intensity of interest)
POINTWISE_ATTN = False  # --pointwise-attn (HSTU): a parallel unnormalised branch, SiLU(logits) / events @ values
FIELD_SE = False  # --field-se (FiBiNET): squeeze-excitation weights of the candidate's PLE input fields
DROP_PATH = 0.0  # --drop-path p (AR13): stochastic depth, set in build()
# DNX1 (1.12, set in build()): causal encoder over the history events with a dense next-event loss at every position.
AUX_TEMPERATURE = 10.0  # --aux-temperature (AUXT1, 4.12): slope of the listwise production-order head target
DIFF_ATTN = False  # --diff-attn (DA1, 2.12): differential attention in the candidate -> history attention (two softmax maps on the two halves of every head, the second without the pair bias, subtracted with a learned lambda per head)
CAUSAL_LAYERS = 0  # --causal-layers N: N pre-norm transformer layers; an event sees only itself and OLDER events; residual branches start at zero
DENSE_NEXT = 0.0  # --dense-next w: weight of the loss "the state of event p predicts the item of the next (newer) event p-1"
HISTORY_F = False  # --history-f (HF1): hf.npy, item-level f1..f5 and log1p(candidate rows) of every history event's item, in the event token
HISTORY_STATS = False  # --history-stats (AR8): hstats.npy popularity of every history event's item in the event token
GRAPH_SYNC = bool(int(os.environ.get("AVITO_GRAPH_SYNC", "0")))
HISTORY_BUCKETS = 0  # --history-buckets K (SP15): batches group feeds by history length in K steps and cut the history to their step
VOLUME_NORM, VOLUME_STALE, VOLUME = False, False, None  # --volume-norm (SC1)
# SC1: log-count columns that grow with the train days behind the feed: (file, cumulative columns, 7-day window columns)
VOLUME_COLUMNS = {"stats": ((5, 6), (0, 1, 4)), "collab3": ((0, 1, 2, 3, 4), ()), "collabskip": ((0, 1), ()), "itemnb": ((0, 1), ()), "itemnb6": ((0, 1), ()), "itemnb9": ((0, 1), ())}


def volume_shift(split: str, data: dict) -> dict:
    """SC1: from every log1p count of VOLUME_COLUMNS subtract log(train L shows behind the feed's day / the same for the
    last train day); the counts of the first days of the window then sit on the scale of the last ones and of val / test."""
    global VOLUME
    if VOLUME is None:
        frame = pl.concat([pl.read_parquet(part, columns=["timestamp", "item_id"]).select(pl.col("timestamp"), pl.col("item_id").list.len().alias("n")) for part in features.parts("train", "L")])
        day = (frame["timestamp"].to_numpy().astype(np.int64) + 3 * 3600) // 86400
        origin = int(day.min())
        VOLUME = (origin, np.cumsum(np.bincount(day - origin, weights=frame["n"].to_numpy().astype(np.float64))))
    origin, cumulative = VOLUME
    last = len(cumulative) - 1
    day = (np.asarray(data["timestamp"]).astype(np.int64) + 3 * 3600) // 86400 - origin
    cap = 8 if (split == "val" and VOLUME_STALE) else last  # val -stale counts stop at 14.09
    through = np.minimum(day - 3, cap)
    window = lambda t: cumulative[np.clip(t, 0, last)] - np.where(t - 7 >= 0, cumulative[np.clip(t - 7, 0, last)], 0)
    ok = through >= 0
    shift_cum = np.where(ok, np.log(np.maximum(cumulative[np.clip(through, 0, last)], 1) / cumulative[last - 3]), 0)
    shift_win = np.where(ok, np.log(np.maximum(window(through), 1) / window(np.array(last - 3))), 0)
    rows = np.diff(data["offsets"])
    shift_cum, shift_win = np.repeat(shift_cum, rows).astype(np.float32), np.repeat(shift_win, rows).astype(np.float32)
    data = dict(data)
    for name, (cum_cols, win_cols) in VOLUME_COLUMNS.items():
        if name not in data:
            continue
        array = np.array(data[name], dtype=np.float32)
        for cols, shift in ((cum_cols, shift_cum), (win_cols, shift_win)):
            for col in cols:
                if col < array.shape[1]:
                    array[:, col] = np.where(array[:, col] > 0, array[:, col] - shift, 0)
        data[name] = array.astype(np.asarray(data[name]).dtype)
    print(f"SC1 {split}: volume shift of the cumulative counts mean {shift_cum.mean():+.3f} (min {shift_cum.min():+.3f}), of the 7-day ones {shift_win.mean():+.3f}", flush=True)
    return data


TOWER_CAP = 0  # --tower-cap (PT5): the position tower sees only the first K places, the rest share one bucket
LAG_MIX = 0.0  # --lag-mix (AU11): this share of train feeds reads <name>-lag7 copies of the lagged inputs
CANDIDATE_DROP = 0.0  # --candidate-drop (AU16)
SPLIT_SHARE, SPLIT_MIN = 0.5, 10
SPLIT_FULL_WIDTH = False
RANDOM_POSTERIOR = os.path.join(os.environ.get("AVITO_CACHE", "/data/avito-cache"), "rp4_train_M_post.npy")  # RW1: RP4 posterior that a train-M feed is randomly ordered
SIZE_POS = False  # SP1 (28.11): with OWN_SIZE, a train feed's size is max(pos) + 1 (train lists have gaps after filtering, val / test have none and no pos)
OWN_SIZE = False  # OS1 (review 28.11): the "feed size" input is the feed's own number of candidates, not the width of its batch (which depends on the batch neighbours)
DECAY_SCOPE = "all"  # WD4: "matrices" = weight decay only on Linear / Embedding weights
SCHEDULE, DECAY_SHARE = "cosine", 0.2  # --split-share, --split-min (AU17 / AU18): chance of the second part, shortest feed that is split
SPLIT_EXACT = False  # --split-exact (AU1g): halves of exactly n/2 packed to a width fixed by the batch width (CUDA graphs)
HISTORY_FILL = ""  # --history-fill (AG62n): <name>_history / <name>_vectors from restore_vectors.py
HOST_TABLE = False  # --host-table (SP7): cache files are read lazily (memmap) and a host split keeps its vector table in RAM;
# the batch producer threads gather the vectors, so the 6.5 GB table of train M leaves the card


def compact_rows(arrays) -> tuple[np.ndarray, np.ndarray]:
    """Sorted distinct table rows used by the arrays (row 0 = "no vector" first) and old row -> new row."""
    used = np.unique(np.concatenate([np.zeros(1, np.int64)] + [np.unique(array).astype(np.int64) for array in arrays]))
    lookup = np.zeros(int(used.max()) + 1, dtype=np.int32)
    lookup[used] = np.arange(len(used), dtype=np.int32)
    return used, lookup


def compact_table(split: str, used: np.ndarray, device: str = "cuda", extra: np.ndarray | None = None) -> torch.Tensor:
    """Vectors of the used rows (+1 shifted indices of the split's embedding memmap), row 0 = zeros, on the GPU (or in RAM)."""
    embeddings = features.item_embeddings(split)
    table = torch.zeros((len(used), embeddings.shape[1]), dtype=torch.int8, device=device)
    rows = used[1:] - 1
    real = rows[rows < embeddings.shape[0]]  # used is sorted: rows past the memmap (restored vectors, --history-fill) come last
    for start in range(0, len(real), 4_000_000):
        chunk = real[start : start + 4_000_000]
        table[1 + start : 1 + start + len(chunk)] = torch.from_numpy(np.ascontiguousarray(embeddings[chunk]))
    if len(real) < len(rows):
        table[1 + len(real) :] = torch.from_numpy(np.ascontiguousarray(extra[rows[len(real) :] - embeddings.shape[0]])).to(device)
    return table


class Split:
    """A split as tensors; cuts padded batches of feeds by index.

    The item table is always on the GPU. The other tensors are on the GPU too when they fit (`host=False`):
    then a batch never touches the CPU. With `host=True` they stay in RAM, a background thread cuts the
    batches and the GPU only gathers the item vectors.
    """

    def __init__(self, split: str, data: dict[str, np.ndarray], host: bool = False, cached_summary: Path | None = None, item_stats: int = 0, mask_missing: bool = False, collab: str = "", shift: bool = False, item_memory: bool = False, neighbours: bool = False, clusters: int = 0, future: bool = False, future_extra: bool = False, future_positives: bool = False):
        """cached_summary: cache folder of the split; the similarity summaries are computed once and stored there.

        mask_missing: history events whose item has no vector are left out of the similarity summaries.
        """
        self.mask_missing = mask_missing
        if VOLUME_NORM:
            data = volume_shift(split, data)
        if LAG_MIX and split == "train":  # AU11: a fixed random share of the feeds sees its counts and votes 7 days old instead of 3
            chosen = np.random.default_rng(12345).random(len(data["offsets"]) - 1) < LAG_MIX
            rows = np.repeat(chosen, np.diff(data["offsets"]))
            data = dict(data)
            for name in [key for key in data if f"{key}-lag7" in data]:
                data[name] = np.where(rows[:, None], np.asarray(data[f"{name}-lag7"]), np.asarray(data[name]))
                print(f"AU11: {name} from {name}-lag7 for {chosen.mean():.0%} of the train feeds", flush=True)
            data = {key: value for key, value in data.items() if not key.endswith("-lag7")}
        self.raw = data
        data = {name: array for name, array in data.items() if not name.startswith("summary") and name not in ("stats-stale", "collab-stale") and (name != "stats" or item_stats) and not name.startswith("collab") and (name != "shift" or shift) and (name not in ("slot", "history_slot") or item_memory) and not name.startswith("neigh") and not name.startswith("oldh") and not name.startswith("clusters") and name != "later_pos" and (name != "future" or future) and name != "future2" and not name.startswith(("futureh", "futuret", "futurep", "futureq", "future-r")) and not name.endswith("-valonly") and (not name.startswith("future_") or future_positives) and not name.startswith(SIDE_FILES)}
        if collab:
            data["collab"] = self.raw[collab if collab in self.raw else "collab"]  # a variant file exists only where it differs
        if item_stats:
            data["stats"] = np.ascontiguousarray(data["stats"][:, :stats_width(item_stats)])
        self.feed_id, self.item_id, self.timestamp = data["feed_id"], data["item_id"], data["timestamp"]
        self.sizes = np.diff(data["offsets"])
        self.lookup = None
        table_device = "cpu" if HOST_TABLE and host else "cuda"
        self.extra_vectors = None
        if HISTORY_FILL:  # AG62n: restored vectors of history events without one, coded -(k+1)
            history = np.array(self.raw[f"{HISTORY_FILL}_history"])
            extra = np.array(self.raw[f"{HISTORY_FILL}_vectors"])
            base = len(data["table"]) if "table" in data else features.item_embeddings(split).shape[0] + 1
            data["history_item"] = np.where(history < 0, base - 1 - history.astype(np.int64), history).astype(np.int32)
            if "table" in data:
                data["table"] = np.concatenate([np.asarray(data["table"]), extra])
            else:
                assert COMPACT_TABLE, "--history-fill on a full train table needs --compact-table"
                self.extra_vectors = extra
        if COMPACT_TABLE and "table" not in data:
            assert not clusters, "--compact-table: cluster ids are indexed by the full table rows"
            sources = [data["item"], data["history_item"]] + ([data["future_item"]] if "future_item" in data else [])
            if neighbours and f"{NEIGH_SOURCE}_table" not in self.raw:  # train neighbour items index the train table too
                sources.append(self.raw[f"{NEIGH_SOURCE}_item"])
            used, self.lookup = compact_rows(sources)
            for name in ("item", "history_item", "future_item"):
                if name in data:
                    data[name] = self.lookup[data[name]]
            self.table = compact_table(split, used, table_device, self.extra_vectors)
        else:
            self.table = item_table(split, data, table_device)
        if future and FUTURE_VARIANT:
            data["future"] = self.raw[f"future{FUTURE_VARIANT}"]
        if future and EXTRA_COLUMNS:
            data["future"] = np.concatenate([data["future"]] + [self.raw[name].astype(data["future"].dtype) for name in EXTRA_COLUMNS.split(",")], axis=1)
        if future and future_extra:  # FF5: the trajectory columns follow the FF4 ones
            data["future"] = np.concatenate([data["future"], self.raw["future2"]], axis=1)
        if "later_pos" in self.raw:
            data["later_pos"] = self.raw["later_pos"]
        if HISTORY_STATS:
            data["history_stats"] = self.raw["hstats"]
        if HISTORY_F:  # HF1
            data["history_f"] = self.raw["hf"]
        # Line K: the micro-category (k-means cluster, clusters.py) of every row of the vector table; 0 = no vector.
        self.cluster_of = None
        if clusters:
            name = f"clusters-{clusters}"
            ids = self.raw[name] if name in self.raw else np.load(cache_folder("train", "M").parent / f"{name}-train.npy")
            self.cluster_of = torch.from_numpy(ids.astype(np.int32)).cuda()
        if neighbours:  # items of similar users (neighbour_items.py): rows of the vector table, 0 = empty
            index = self.raw[f"{NEIGH_SOURCE}_item"].astype(np.int64)
            if f"{NEIGH_SOURCE}_table" in self.raw:  # val and test: these are train items, their vectors extend the table of the split
                index = np.where(index > 0, index + len(self.table) - 1, 0)
                self.table = torch.cat([self.table, torch.from_numpy(np.array(self.raw[f"{NEIGH_SOURCE}_table"])).to(self.table.device)])
            elif self.lookup is not None:
                index = self.lookup[index]
            data["neigh_item"], data["neigh_score"] = index.astype(np.int32), self.raw[f"{NEIGH_SOURCE}_score"]
        self.host, self.store = host, "cpu" if host else "cuda"
        self.history_length = np.asarray(data["history_length"])
        self.host_vectors = self.table.device.type == "cpu"  # SP7: set before summaries() streams batches
        skip = {"feed_id", "item_id", "timestamp"}
        # np.array: a memmap (--host-table) is copied into RAM here, only for the arrays the run uses
        self.data = {name: torch.from_numpy(np.array(array) if HOST_TABLE else array).to(self.store) for name, array in data.items() if name not in skip}
        moscow = self.timestamp.astype(np.int64) + 3 * 3600
        clock = np.stack([moscow // 3600 % 24, (moscow // 86400 + 3) % 7], axis=1).astype(np.int8)  # hour, weekday (0 = Monday)
        self.data["clock"] = torch.from_numpy(clock).to(self.store)
        self.data["day"] = torch.from_numpy((moscow // 86400).astype(np.int32)).to(self.store)
        if cached_summary is not None:
            path = cached_summary / (f"summary-{HISTORY_FILL}.npy" if HISTORY_FILL else "summary-masked.npy" if mask_missing else "summary.npy")
            if not path.exists():  # atomic (MM1, 30.11): a killed run must not leave a partial cache file
                with open(path.with_suffix(".partial"), "wb") as file:
                    np.save(file, self.summaries())
                path.with_suffix(".partial").replace(path)
            self.data["summary"] = torch.from_numpy(np.load(path)).to(self.store)

    @torch.inference_mode()
    def summaries(self) -> np.ndarray:
        """Similarity summaries of every candidate, float16 [candidates, SIMILARITY_FEATURES]; they do not depend on the weights."""
        result = np.zeros((len(self.item_id), SIMILARITY_FEATURES), dtype=np.float16)
        for batch in self.stream(self.batches(np.arange(len(self.sizes)), 48000, 1024, shuffle=False)):
            items, events = F.normalize(batch["item"].float(), dim=-1), F.normalize(batch["history_item"].float(), dim=-1)
            valid = torch.arange(events.shape[1], device=events.device)[None, :] < batch["history_length"][:, None]
            if self.mask_missing:
                valid = valid & ~(batch["history_item"] == 0).all(-1)
            same = batch["category"][:, :, None] == batch["history_category"][:, None, :]
            summary = Ranker.similarity(items @ events.transpose(1, 2), valid, same, batch["history_type"] == 1)
            result[batch["rows"][batch["mask"]].cpu().numpy()] = summary[batch["mask"]].half().cpu().numpy()
        return result

    def cut(self, feeds: np.ndarray) -> dict[str, torch.Tensor]:
        """A batch on the store device, item vectors still as indices."""
        data, feeds = self.data, torch.from_numpy(feeds).to(self.store)
        start, size = data["offsets"][feeds], data["offsets"][feeds + 1] - data["offsets"][feeds]
        column = torch.arange(int(size.max()), device=self.store)
        mask = column[None, :] < size[:, None]  # True = real candidate
        rows = (start[:, None] + column[None, :]).clamp_max(len(data["item"]) - 1)
        batch = {"rows": rows, "mask": mask, "floats": data["floats"][rows], "category": data["category"][rows], "item": data["item"][rows], "user": data["user"][feeds], "unknown": data["unknown"][feeds], "clock": data["clock"][feeds], "day": data["day"][feeds]}
        batch.update({name: data[name][feeds] for name in ("history_item", "history_category", "history_type", "history_source", "history_length")})
        if "regime" in data:  # RG1: per-feed regime input
            batch["regime"] = data["regime"][feeds]
        if "feedw" in data:  # RW1: loss weight of the feed (random-order train feeds weigh more)
            batch["feedw"] = data["feedw"][feeds]
        if "history_slot" in data:
            batch["history_slot"] = data["history_slot"][feeds]
        if "history_stats" in data:
            batch["history_stats"] = data["history_stats"][feeds]
        if "history_f" in data:  # HF1
            batch["history_f"] = data["history_f"][feeds]
        if HISTORY_BUCKETS:  # SP15: the batch's history is cut to its step (the events beyond it are padding of every feed)
            width = int((history_step(self.history_length[feeds.cpu().numpy()]).max() + 1) * (HISTORY // HISTORY_BUCKETS))
            for name in ("history_item", "history_category", "history_type", "history_source", "history_slot", "history_stats", "history_f"):  # REV3: AR8 / HF1 too
                if name in batch:
                    batch[name] = batch[name][:, :width]
        for name in ("neigh_item", "neigh_score", "future_item", "future_category"):
            if name in data:
                batch[name] = data[name][feeds]
        for name in ("target", "pos", "summary", "stats", "collab", "shift", "slot", "later_pos", "future", "teacher"):
            if name in data:
                batch[name] = data[name][rows]
        if getattr(self, "host_vectors", False):  # SP7: the vectors are gathered here, in the producer thread
            for name in ("item", "history_item", "future_item", "neigh_item"):
                if name in batch:
                    batch[f"{name}_vector"] = self.table[batch[name].long()]
        return {name: tensor.pin_memory() for name, tensor in batch.items()} if self.host and getattr(self, "pin", True) else batch

    def finish(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        batch = {name: tensor.cuda(non_blocking=True) for name, tensor in batch.items()}
        for name in ("category", "history_category", "history_type", "history_source", "history_length", "slot", "history_slot"):
            if name in batch:
                batch[name] = batch[name].long()
        if self.cluster_of is not None:  # before the rows of the table are replaced by the vectors
            batch["cluster"] = self.cluster_of[batch["item"].long()].long()
        batch["item"] = batch.pop("item_vector") if "item_vector" in batch else self.table[batch["item"].long()]
        batch["history_index"] = batch["history_item"].long()
        if self.cluster_of is not None:
            batch["history_cluster"] = self.cluster_of[batch["history_item"].long()].long()
        if "future_item" in batch:  # N3: rows of the train vector table, like the candidates
            batch["future_valid"] = batch["future_item"] > 0
            batch["future_item"] = batch.pop("future_item_vector") if "future_item_vector" in batch else self.table[batch["future_item"].long()]
            batch["future_category"] = batch["future_category"].long()
        if "neigh_item" in batch:
            batch["neigh_valid"] = batch["neigh_item"] > 0
            batch["neigh_item"] = batch.pop("neigh_item_vector") if "neigh_item_vector" in batch else self.table[batch["neigh_item"].long()]
        batch["history_item"] = batch.pop("history_item_vector") if "history_item_vector" in batch else self.table[batch["history_item"].long()]
        if "target" in batch:
            batch["target"] = batch["target"].float() * batch["mask"]
        if "pos" in batch:
            batch["pos"] = batch["pos"].long()
        return batch

    def stream(self, batches: list[np.ndarray]):
        """Ready GPU batches; with host storage they are cut ahead of time in a background thread."""
        if not self.host:
            for feeds in batches:
                yield self.finish(self.cut(feeds))
            return
        ready = queue.Queue(maxsize=16)

        def produce(share):
            for feeds in share:
                ready.put(self.cut(feeds))
            ready.put(None)

        # Several producers: order is irrelevant for training, and prediction scatters by row index.
        shares = [batches[index::PRODUCERS] for index in range(PRODUCERS)]
        for share in shares:
            threading.Thread(target=produce, args=(share,), daemon=True).start()
        finished = 0
        while finished < len(shares):
            batch = ready.get()
            if batch is None:
                finished += 1
            else:
                yield self.finish(batch)

    def batches(self, feeds: np.ndarray, tokens: int, max_feeds: int, shuffle: bool, generator: np.random.Generator | None = None, bucketed: bool = False):
        """Feeds of similar size go together; a batch holds at most `tokens` padded candidates.

        bucketed (--graphs): the widest feed is rounded up to a size bucket, so the batch fits the fixed shape of a CUDA graph.
        """
        widen = bucket_of if bucketed else (lambda size: size)
        # SP15: with --history-buckets the feeds also sort by their history step (first key), and a batch never mixes steps
        step = history_step(self.history_length) if HISTORY_BUCKETS else np.zeros(len(self.sizes), dtype=np.int64)
        order = lambda chunk: chunk[np.lexsort((self.sizes[chunk], step[chunk]))]
        if shuffle:
            feeds = generator.permutation(feeds)
            # Sort by size inside large random chunks: little padding, still random batches.
            chunks = [order(chunk) for chunk in np.array_split(feeds, max(len(feeds) // 20000, 1))]
            feeds = np.concatenate(chunks)
        else:
            feeds = order(feeds)
        result, start = [], 0
        while start < len(feeds):
            stop, largest = start, 0
            while stop < len(feeds) and stop - start < max_feeds:
                largest_next = max(largest, widen(int(self.sizes[feeds[stop]])))
                if stop > start and (largest_next * (stop - start + 1) > tokens or step[feeds[stop]] != step[feeds[start]]):
                    break
                largest, stop = largest_next, stop + 1
            result.append(feeds[start:stop])
            start = stop
        if shuffle:
            result = [result[index] for index in generator.permutation(len(result))]
        return result


def history_step(lengths: np.ndarray) -> np.ndarray:
    """SP15: the history step of every feed, 0 .. HISTORY_BUCKETS - 1; the history of a batch is cut to (step + 1) * HISTORY / K."""
    size = HISTORY // HISTORY_BUCKETS
    return np.clip((np.asarray(lengths).astype(np.int64) - 1) // size, 0, HISTORY_BUCKETS - 1)


# --graphs: candidate counts are rounded up to these sizes (steps of ~12%), one CUDA graph per size.
GRAPH_BUCKETS = sorted({int(round(8 * 1.12 ** power)) for power in range(60)})


def own_size(batch: dict) -> torch.Tensor:
    """OS1 / SP1: the feed's own size, float [feeds]; with SIZE_POS and production positions in the batch (train), max(pos) + 1."""
    size = batch["mask"].sum(1).float()
    if SIZE_POS and "pos" in batch:
        pos = batch["pos"].long()
        pos = torch.where(pos >= RANDOM_MARK, pos - RANDOM_MARK, pos)  # EB4 marks of randomized feeds
        size = torch.maximum(size, (pos.masked_fill(~batch["mask"], -1).max(1).values + 1).float())
    return size


def bucket_of(size: int) -> int:
    return next(bucket for bucket in GRAPH_BUCKETS if bucket >= size)


PER_CANDIDATE = ("rows", "mask", "floats", "category", "item", "target", "pos", "summary", "stats", "collab", "shift", "slot", "later_pos", "future", "cluster", "teacher")


class GraphStep:
    """--graphs: the forward and backward passes of a training step (main loss and the next-event task) are recorded once
    per batch shape as a CUDA graph and replayed: one launch instead of hundreds of small kernels from the Python thread.

    A batch is padded to (feeds, bucket): extra candidate columns are masked out, extra feeds get one masked-in dummy
    candidate without a click and weight 0 in the loss, so the loss is the mean over the real feeds as before. Gradients
    accumulate into fixed .grad tensors (zeroed before every replay); the optimizer, clipping and any extra eager passes
    (labeled val) run outside the graph on the same .grad tensors.
    """

    def __init__(self, model, compute, tokens: int, max_feeds: int):
        self.model, self.compute, self.tokens, self.max_feeds = model, compute, tokens, max_feeds
        self.graphs, self.pool = {}, None
        self.split = False  # AU1g: batches arrive split in two (twice the feeds of the unsplit width, half the width)
        for parameter in model.parameters():
            if parameter.requires_grad and parameter.grad is None:
                parameter.grad = torch.zeros_like(parameter)
        self.grads = [parameter.grad for parameter in model.parameters() if parameter.requires_grad]

    def shape(self, width: int, history: int = HISTORY, full: int | None = None) -> tuple[int, int, int]:
        if self.split and full is not None:
            return 2 * max(1, min(self.max_feeds, self.tokens // bucket_of(full))), bucket_of(width), history
        bucket = bucket_of(width)
        return max(1, min(self.max_feeds, self.tokens // bucket)), bucket, history

    def fill(self, static: dict, batch: dict) -> None:
        feeds, width = batch["mask"].shape
        for name, value in batch.items():
            target = static[name]
            target.zero_()
            if name in PER_CANDIDATE:
                target[:feeds, :width].copy_(value)
            else:
                target[:feeds].copy_(value)
        static["mask"][feeds:, 0] = True  # a dummy candidate keeps the softmax of an empty feed finite
        static["real"].zero_()
        static["real"][:feeds] = 1
        static["width"].fill_(width)  # the network input log1p(batch width) keeps the unpadded width

    def capture(self, batch: dict, key) -> tuple:
        feeds, bucket, _ = key
        static = {}
        for name, value in batch.items():
            size = list(value.shape)
            size[0] = feeds
            if name in PER_CANDIDATE:
                size[1] = bucket
            static[name] = torch.zeros(size, dtype=value.dtype, device=value.device)
        static["real"] = torch.zeros(feeds, device=batch["mask"].device)
        static["width"] = torch.zeros(feeds, device=batch["mask"].device)
        self.fill(static, batch)
        if self.pool is None:  # warm-up once, outside any graph (lazy initializations, cuBLAS workspaces)
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(2):
                    self.compute(static)
            torch.cuda.current_stream().wait_stream(side)
        if GRAPH_SYNC:
            torch.cuda.synchronize()
            print("GRAPH_SYNC capture", key, "batch", tuple(batch["mask"].shape), "history", tuple(batch["history_type"].shape), flush=True)
        torch._foreach_zero_(self.grads)
        # The graph keeps its activations in its own pool: blocks cached by eager passes would be a second copy (16 GB card).
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.pool, capture_error_mode="thread_local"):  # batch producer threads pin memory meanwhile
            value = self.compute(static)
        self.pool = graph.pool()
        return graph, static, value

    def ensure(self, batch: dict, full: int | None = None) -> None:
        """Capture the graph of this batch's shape now, without a replay (gradients stay as they are zeroed before replays)."""
        key = self.shape(batch["mask"].shape[1], batch["history_type"].shape[1], full)
        if key not in self.graphs:
            self.graphs[key] = self.capture(batch, key)

    def __call__(self, batch: dict, full: int | None = None) -> torch.Tensor:
        key = self.shape(batch["mask"].shape[1], batch["history_type"].shape[1], full)
        assert batch["mask"].shape[0] <= key[0], (batch["mask"].shape, key)
        if key not in self.graphs:
            self.graphs[key] = self.capture(batch, key)
        graph, static, value = self.graphs[key]
        self.fill(static, batch)
        torch._foreach_zero_(self.grads)
        graph.replay()
        if GRAPH_SYNC:  # debug: find the replay that breaks (AVITO_GRAPH_SYNC=1)
            try:
                torch.cuda.synchronize()
            except Exception:
                print("GRAPH_SYNC failed at key", key, "feeds", batch["mask"].shape, "history", batch["history_type"].shape, "max length", int(batch["history_length"].max()), "graphs", len(self.graphs), flush=True)
                raise
            if not torch.isfinite(value).all():
                print("GRAPH_SYNC non-finite loss at key", key, "feeds", tuple(batch["mask"].shape), "history", tuple(batch["history_type"].shape), "lengths", int(batch["history_length"].min()), int(batch["history_length"].max()), flush=True)
        return value


POSITION_BUCKETS = 40
EXACT_POSITIONS, END_BUCKETS, RANDOM_MARK = 302, 8, 1000  # EB1: --pos-exact table (301+ share the last cell), --end-bias table
# f1..f5 are clipped: these exact values are boundaries (or "no value") and behave differently from their neighbours.
BOUNDARIES = [(0, 1 / 56), (0, 55 / 56), (1, 0.0), (1, 1 / 64), (1, 63 / 64), (2, 1 / 62), (2, 61 / 62), (3, 1 / 64), (3, 63 / 64), (4, 0.0), (4, 1 / 62), (4, 61 / 62)]


def stats_width(item_stats) -> int:
    """Number of item popularity inputs; runs made before the option became a number stored True for two."""
    return 2 if item_stats is True else int(item_stats)


def pos_ranks(pos: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """PT5: rank of pos inside each feed from the top, 0..n-1 (pos itself has holes of the filtered shows)."""
    feed = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    order = np.lexsort((np.asarray(pos), feed))
    rank = np.empty(len(order), dtype=np.int16)
    rank[order] = (np.arange(len(order)) - np.repeat(offsets[:-1], np.diff(offsets))).astype(np.int16)
    return rank


def length_weights(pos: np.ndarray, offsets: np.ndarray, clip: float) -> np.ndarray:
    """LN2: per-candidate [1, w(feed)] with w = p_val(length) / p_train(shows) in length bins, normalized to mean 1 over feeds."""
    shows = np.maximum.reduceat(np.asarray(pos).astype(np.int64), offsets[:-1]) + 1
    val_sizes = np.diff(np.load(cache_folder("val", None) / "offsets.npy"))
    edges = np.array([0, 6, 8, 10, 13, 16, 20, 25, 29, 30, 31, 32, 36, 41, 51, 61, 81, 101, 151, 201, 10**6])
    p_val = np.histogram(val_sizes, edges)[0] / len(val_sizes)
    p_train = np.histogram(shows, edges)[0] / len(shows)
    ratio = np.clip(p_val / np.maximum(p_train, 1e-9), 1 / clip, clip)
    weight = ratio[np.clip(np.searchsorted(edges, shows, side="right") - 1, 0, len(ratio) - 1)]
    weight = weight / weight.mean()
    click.echo(f"LN2: length weights per bin {np.round(ratio, 2).tolist()}, feeds min {weight.min():.2f} max {weight.max():.2f}")
    out = np.ones((int(offsets[-1]), 2), np.float16)
    out[:, 1] = np.repeat(weight, np.diff(offsets)).astype(np.float16)
    return out


def stop_flags(pos: np.ndarray, target: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """SP1: the not-clicked candidate at the stop point of the log (LS1): last shown when the log goes past place 30,
    third from the end when it ends by place 29, any of the last three when it ends at 30. int8 per candidate."""
    pos = np.asarray(pos).astype(np.int64); sizes = np.diff(offsets); feed = np.repeat(np.arange(len(sizes)), sizes)
    order = np.lexsort((-pos, feed)); end = np.empty(len(pos), np.int64); end[order] = np.arange(len(pos)) - offsets[:-1][feed[order]]
    last = np.maximum.reduceat(pos, offsets[:-1])[feed]
    stop = ((last >= 31) & (end == 0)) | ((last <= 29) & (end == 2)) | ((last == 30) & (end <= 2))
    return (stop & (np.asarray(target) == 0)).astype(np.int8)


def apply_stop(batch: dict, weight: float) -> dict:
    """SP1: the stop-point candidates become soft positives with this target (or leave the softmax when weight < 0)."""
    if "later_pos" not in batch:
        return batch
    stop = batch["later_pos"].bool() & batch["mask"]
    batch = dict(batch)
    if weight < 0:
        batch["mask"] = batch["mask"] & ~stop
    else:
        batch["target"] = torch.where(stop, torch.full_like(batch["target"], weight), batch["target"])
    return batch


def end_places(pos: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """EB1: place of each candidate from the end of its feed (0 = the largest pos), capped at END_BUCKETS - 1."""
    key = pos.float().masked_fill(~mask, float("-inf"))
    order = key.argsort(dim=-1, descending=True, stable=True)
    place = torch.empty_like(order)
    place.scatter_(-1, order, torch.arange(order.shape[-1], device=order.device).expand_as(order))
    return place.clamp_max(END_BUCKETS - 1)


def position_bucket(pos: torch.Tensor) -> torch.Tensor:
    """Positions 0..19 one by one, then tens up to 200+."""
    return torch.where(pos < 20, pos, 20 + ((pos - 20) // 10).clamp_max(POSITION_BUCKETS - 21)).clamp(0, POSITION_BUCKETS - 1)


def candidate_layout(config: dict) -> list[tuple[str, int]]:
    """Input blocks of the candidate MLP in the order Ranker.forward concatenates them."""
    width, collab = config["width"], config.get("collab_width", 2 if config.get("collab") else 0)
    blocks = [("base", width + len(FLOATS) + 3 + 16 + SIMILARITY_FEATURES)]
    if config.get("clusters", 0):
        blocks.append(("cluster", 32))
    if config.get("feed_ranks"):
        blocks.append(("ranks", len(FLOATS) + 1 + SIMILARITY_FEATURES))
    if config.get("item_stats"):
        blocks.append(("stats", stats_width(config["item_stats"])))
    if config.get("future"):
        blocks.append(("future", config.get("future_width", 8)))
        if config.get("future_extra"):
            blocks.append(("future_extra", 16))
    if collab:
        blocks += [(f"collab{index}", 1) for index in range(collab)] + [("collab_flag", 1)]
    if config.get("item_memory", 0):
        blocks.append(("memory", config.get("memory_width", MEMORY_WIDTH)))
    if config.get("f_flags"):
        blocks.append(("flags", len(BOUNDARIES)))
    if config.get("f_bins", 0):
        blocks.append(("bins", len(FLOATS) * config["f_bins"]))
    if config.get("ple", ""):  # PL1-PL3: an embedding of every scalar input (all but the item vector and the category embedding)
        blocks.append(("ple", ple_count(blocks, width) * config.get("ple_dim", PLE_DIM)))
    return blocks


PLE_BINS, PLE_DIM = 16, 8
EVENT_GROUPS = 3  # PL7: feed click (type 1, source 1), other type-1 events, strong events (type != 1)
PAIR_BINS = 8  # PL4/PL5/AR5: bins of the pair-feature codes


def ple_count(blocks, width: int) -> int:
    """Number of scalar candidate inputs: everything in the blocks but the item vector (width) and the category embedding (16)."""
    return sum(size for _, size in blocks) - width - 16


def tree_edges(values: np.ndarray, target: np.ndarray, bins: int) -> np.ndarray:
    """PL2: bin edges where the click rate changes - a greedy Gini tree over 256 quantile thresholds, leaves of 0.5%+."""
    grid = np.unique(np.quantile(values, np.linspace(0, 1, 257)))
    if len(grid) < 3:
        return np.r_[grid, np.full(bins + 1 - len(grid), grid[-1])]
    bucket = np.clip(np.searchsorted(grid, values, side="right") - 1, 0, len(grid) - 2)
    count = np.bincount(bucket, minlength=len(grid) - 1).astype(np.float64)
    clicks = np.bincount(bucket, weights=target, minlength=len(grid) - 1)
    least = 0.005 * len(values)
    impurity = lambda n, k: np.where(n > 0, k - k * k / np.maximum(n, 1), 0.0)  # n * p * (1 - p)
    cuts, segments = [], [(0, len(count))]
    while len(cuts) < bins - 1:
        best = None
        for index, (a, b) in enumerate(segments):
            n, k = np.cumsum(count[a:b]), np.cumsum(clicks[a:b])
            left_n, left_k, right_n, right_k = n[:-1], k[:-1], n[-1] - n[:-1], k[-1] - k[:-1]
            gain = impurity(n[-1], k[-1]) - impurity(left_n, left_k) - impurity(right_n, right_k)
            gain[(left_n < least) | (right_n < least)] = -1
            if len(gain) and gain.max() > 0 and (best is None or gain.max() > best[0]):
                best = (gain.max(), index, a + 1 + int(gain.argmax()))
        if best is None:
            break
        _, index, cut = best
        a, b = segments.pop(index)
        segments += [(a, cut), (cut, b)]
        cuts.append(cut)
    edges = np.r_[grid[0], np.sort(grid[cuts]), grid[-1]]
    return np.r_[edges, np.full(bins + 1 - len(edges), edges[-1])]


def warm_start(model, saved: dict, config: dict) -> list[str]:
    """Copy a trained model into a new one with possibly more inputs; returns the names of the new blocks."""
    old_state, old_config = saved["state_dict"], saved["config"]
    state = model.state_dict()
    for name, value in old_state.items():
        if name in state and state[name].shape == value.shape:
            state[name] = value.clone()
    old_blocks, new_blocks = candidate_layout(old_config), candidate_layout(config)
    old_start, new_start = {}, {}
    for blocks, starts in ((old_blocks, old_start), (new_blocks, new_start)):
        position = 0
        for name, size in blocks:
            starts[name] = (position, size)
            position += size
    key = "candidate.0.weight"
    if key in old_state and state[key].shape != old_state[key].shape:
        weight = torch.zeros_like(state[key])
        for name, (start, size) in new_start.items():
            if name in old_start:  # a widened block (FF4 + Z4 time columns) keeps the old columns in front
                common = min(size, old_start[name][1])
                weight[:, start : start + common] = old_state[key][:, old_start[name][0] : old_start[name][0] + common]
        state[key] = weight
    for name in state:  # new attention blocks start silent: the warm model computes what the old one did
        if name not in old_state and name.endswith((".neigh_biased.output.weight", ".neigh_biased.output.bias")):
            state[name] = torch.zeros_like(state[name])
    model.load_state_dict(state)
    return [name for name in new_start if name not in old_start]


def build(config: dict) -> "Ranker":
    """The model of a run config; options added later default to off."""
    global QK_NORM, DROP_PATH, ATTN_MASS, POINTWISE_ATTN, FIELD_SE, CAUSAL_LAYERS, DENSE_NEXT, DIFF_ATTN
    QK_NORM = config.get("qk_norm", False)
    CAUSAL_LAYERS, DENSE_NEXT = config.get("causal_layers", 0), config.get("dense_next", 0.0)
    DIFF_ATTN = config.get("diff_attn", False)
    ATTN_MASS, POINTWISE_ATTN, FIELD_SE = config.get("attn_mass", False), config.get("pointwise_attn", False), config.get("field_se", False)
    DROP_PATH = config.get("drop_path", 0.0)
    config = {**config, "collab": config.get("collab_width", 2 if config.get("collab") else 0)}  # the model needs the number of columns
    extra = {name: config.get(name, default) for name, default in (("user_flag", False), ("norm_inputs", False), ("position_tower", False), ("position_dropout", 0.0), ("end_bias", False), ("pos_exact", False), ("end_by_length", False), ("random_scope", ""), ("history_layers", 0), ("attention_bias", False), ("time_token", False), ("item_stats", False), ("f_flags", False), ("f_bins", 0), ("mask_missing", False), ("aux_position", False), ("item_memory", 0), ("memory_width", MEMORY_WIDTH), ("memory_history", True), ("member", False), ("pair_extra", False), ("pair_learned", False), ("self_bias", False), ("no_self", False), ("next_task", False), ("self_learned", False), ("pair_projections", 1), ("heads", 4), ("ffn", 4), ("user_stats", False), ("event_repeats", False), ("clusters", 0), ("cluster_pairs", False), ("feed_ranks", False), ("future", False), ("future_extra", False), ("future_width", 8), ("domain", False), ("neighbour_items", False), ("pair_asym", False), ("pair_typed", False), ("pair_category", False), ("collab", False), ("pair_values", False), ("cross_scalars", False), ("feed_history", False), ("interests", 0), ("tail_bank", 0), ("tail_tokens", 16), ("pair_drop", 0.0), ("ple", ""), ("pair_ple", False), ("self_ple", False), ("pair_position", False), ("ple_by_type", False), ("attention_gate", False), ("maxsim", 0), ("history_temper", False), ("future_gate", False), ("history_stats", False), ("self_diff", 0), ("category_film", False), ("feed_counts", False), ("user_mlp", False), ("kernel_pairs", False), ("second_pass", False), ("retrieval", 0), ("regime_flag", False), ("history_f", False), ("neighbour_channels", 2))}
    return Ranker(config["width"], config["layers"], dropout=config["dropout"], use_history=not config["no_history"], **extra)


def calibrate_ple(model, train, allowed, config) -> None:
    """PL1-PL3: the scalar inputs of ~2 million train candidates set the bin edges (or the shift and scale)."""
    model.eval()
    model.ple_capture = []
    feeds = np.sort(np.random.default_rng(0).choice(allowed, min(len(allowed), 30_000), replace=False))
    with torch.no_grad():
        for batch in train.stream(train.batches(feeds, config["tokens"], config["max_feeds"], False)):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                model(batch)
    values = torch.cat([value for value, _ in model.ple_capture]).numpy().astype(np.float64)
    target = torch.cat([clicks for _, clicks in model.ple_capture]).numpy()
    model.ple_capture = None
    model.train()
    if model.ple == "quantile":
        edges = np.quantile(values, np.linspace(0, 1, PLE_BINS + 1), axis=0).T
    elif model.ple == "target":
        edges = np.stack([tree_edges(values[:, column], target, PLE_BINS) for column in range(values.shape[1])])
    else:
        edges = np.zeros((values.shape[1], PLE_BINS + 1))
        model.ple_shift.copy_(torch.from_numpy(values.mean(0)))
        model.ple_scale.copy_(torch.from_numpy(values.std(0)).clamp_min(1e-3))
    model.ple_edges.copy_(torch.from_numpy(edges))
    distinct = [len(np.unique(row)) - 1 for row in edges]
    click.echo(f"PLE {model.ple}: {values.shape[1]} scalars from {len(values)} candidates; distinct bins per scalar {distinct}")


class Several:
    """Several optimizers (or their schedules) driven as one: TR1 runs Muon on the block matrices and AdamW on the rest."""

    def __init__(self, parts):
        self.parts = parts

    def zero_grad(self, set_to_none=True):
        for part in self.parts:
            part.zero_grad(set_to_none=set_to_none)

    def step(self):
        for part in self.parts:
            part.step()

    @property
    def last_epoch(self):
        return self.parts[0].last_epoch

    @property
    def total_steps(self):
        return self.parts[0].total_steps


def make_optimizer(model, kind: str, learning_rate: float, weight_decay: float, fused: bool, total_steps: int, warmup: float):
    """AdamW on everything, or (TR1) Muon on the 2-D weights of the blocks with the AdamW-matched step size and AdamW on the rest."""
    cycle = lambda optimizer: torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=learning_rate, total_steps=total_steps, pct_start=warmup, anneal_strategy="cos")
    if SCHEDULE == "wsd":  # WS1 (23.11, public solution write-up): warm-up, constant rate, linear decay to 3% over the last DECAY_SHARE of the steps
        def wsd(optimizer):
            rise, fall = max(1, int(total_steps * warmup)), int(total_steps * (1 - DECAY_SHARE))
            shape = lambda step: min(1.0, (step + 1) / rise) if step < fall else 1.0 - 0.97 * min(1.0, (step - fall) / max(1, total_steps - fall))
            schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, shape)
            schedule.total_steps = total_steps  # the training loop stops stepping at total_steps - 1, as with OneCycleLR
            return schedule
        cycle = wsd
    if SCHEDULE in ("constant", "decay"):  # ES1 (27.11): trunk = warm-up then a constant rate; branch = linear decay to 3% from the trunk rate
        def flat(optimizer):
            rise = max(1, int(total_steps * warmup))
            shape = (lambda step: min(1.0, (step + 1) / rise)) if SCHEDULE == "constant" else (lambda step: 1.0 - 0.97 * min(1.0, step / max(1, total_steps)))
            schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, shape)
            schedule.total_steps = total_steps + 1
            return schedule
        cycle = flat
    if kind == "adamw":
        if DECAY_SCOPE == "matrices":  # WD4 (review 28.11): decay only the weights of Linear and Embedding layers; biases, norms and free curves (PLE, pair biases) are not pulled to 0
            decayed = {id(module.weight) for module in model.modules() if isinstance(module, (nn.Linear, nn.Embedding)) and module.weight is not None}
            groups = [{"params": [p for p in model.parameters() if id(p) in decayed], "weight_decay": weight_decay},
                      {"params": [p for p in model.parameters() if id(p) not in decayed], "weight_decay": 0.0}]
            click.echo(f"WD4: weight decay on {sum(p.numel() for p in groups[0]['params'])} parameters, none on {sum(p.numel() for p in groups[1]['params'])}")
            optimizer = torch.optim.AdamW(groups, lr=learning_rate, fused=fused)
            return optimizer, cycle(optimizer)
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay, fused=fused)
        return optimizer, cycle(optimizer)
    matrices = [p for name, p in model.named_parameters() if name.startswith("blocks.") and p.ndim == 2 and min(p.shape) > 8]
    chosen = {id(p) for p in matrices}
    rest = [p for p in model.parameters() if id(p) not in chosen]
    optimizers = [torch.optim.Muon(matrices, lr=learning_rate, weight_decay=weight_decay, adjust_lr_fn="match_rms_adamw"),
                  torch.optim.AdamW(rest, lr=learning_rate, weight_decay=weight_decay, fused=fused)]
    return Several(optimizers), Several([cycle(optimizer) for optimizer in optimizers])


class GradReverse(torch.autograd.Function):
    """Identity forward, minus the gradient backward (domain-adversarial training)."""

    @staticmethod
    def forward(context, value):
        return value.view_as(value)

    @staticmethod
    def backward(context, grad):
        return -grad


class PairCodes(torch.autograd.Function):
    """PLE codes of uniform bins, clamp(t - b, 0, 1) for b < bins, flattened per feature: [..., F] -> [..., F * bins] in
    `dtype`. Only t is saved; the backward pass passes the gradient where 0 < t - b < 1 (as clamp does)."""

    @staticmethod
    def forward(ctx, t, bins, dtype):
        ctx.save_for_backward(t)
        ctx.bins = bins
        steps = torch.arange(bins, device=t.device, dtype=t.dtype)
        out = torch.empty(*t.shape, bins, device=t.device, dtype=dtype)
        for feature in range(t.shape[-1]):
            out[..., feature, :] = (t[..., feature, None] - steps).clamp(0, 1)
        return out.flatten(-2)

    @staticmethod
    def backward(ctx, grad):
        # d code_b / d t = 1 only in the bin b = floor(t) (0 <= t < bins): a gather of the gradient, no float32 copies per bin.
        # (At the measure-zero points t = b the old form summed two bins; the codes are continuous there.)
        t, = ctx.saved_tensors
        index = t.detach().nan_to_num(0.0).floor().clamp(0, ctx.bins - 1).long()  # NaN would become int64 min: out of bounds
        grad = grad.unflatten(-1, (t.shape[-1], ctx.bins))
        picked = grad.gather(-1, index[..., None]).squeeze(-1).float()
        return picked * ((t >= 0) & (t <= ctx.bins)), None, None


class PairCodesMajor(torch.autograd.Function):
    """PairCodes in the feature-major layout of --fast-pairs: t [B, F, N, H] -> codes [B, F * bins, N, H] in `dtype`."""

    @staticmethod
    def forward(ctx, t, bins, dtype):
        ctx.save_for_backward(t)
        ctx.bins = bins
        steps = torch.arange(bins, device=t.device, dtype=t.dtype).view(1, bins, 1, 1)
        out = torch.empty(t.shape[0], t.shape[1], bins, *t.shape[2:], device=t.device, dtype=dtype)
        for feature in range(t.shape[1]):
            out[:, feature] = (t[:, feature, None] - steps).clamp(0, 1)
        return out.flatten(1, 2)

    @staticmethod
    def backward(ctx, grad):
        t, = ctx.saved_tensors
        index = t.detach().nan_to_num(0.0).floor().clamp(0, ctx.bins - 1).long()  # NaN would become int64 min: out of bounds
        picked = grad.unflatten(1, (t.shape[1], ctx.bins)).gather(2, index[:, :, None]).squeeze(2).float()
        return picked * ((t >= 0) & (t <= ctx.bins)), None, None


DIFF_LAMBDA = 0.3  # DA1: initial lambda of the differential attention
FAST_PAIRS = False  # --fast-pairs: pair features of the history attention in the layout [B, F, N, H], H padded to a multiple of 8


class BiasedAttention(nn.Module):
    """Attention of candidates to history whose logits get a learned multiple of given pair features (per head)."""

    def __init__(self, width: int, heads: int, dropout: float, pair_features: int, pair_values: bool = False, ple_features: int = 0, gate: bool = False, temper_bins: int = 0, history: bool = False):
        super().__init__()
        # 30.11 architecture ideas, on the candidate -> history attention only (history=True), zero output at the start
        self.mass = nn.Linear(heads, width) if history and ATTN_MASS else None
        self.pointwise = nn.Linear(width, width) if history and POINTWISE_ATTN else None
        for layer in (self.mass, self.pointwise):
            if layer is not None:
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)
        self.heads, self.dropout = heads, dropout
        # DA1: differential attention (Ye et al. 2024): attention = softmax(q1 k1 + bias) - lambda softmax(q2 k2), the halves of the head dimension; the result is RMS-normalised per head
        # and scaled by (1 - lambda_0); lambda is a learned scalar per head
        self.diff_lambda = nn.Parameter(torch.full((heads,), DIFF_LAMBDA)) if history and DIFF_ATTN else None
        self.diff_weight = nn.Parameter(torch.full((width // heads,), 1.0 - DIFF_LAMBDA)) if history and DIFF_ATTN else None
        # PL10: inverse temperature per head as a learned curve of log(history length), exp(codes @ temper) = 1 at the start.
        self.temper = nn.Parameter(torch.zeros(heads, temper_bins)) if temper_bins else None
        # AR11: LayerNorm of queries and keys per head (QK-norm), set by build() from the config
        self.q_norm, self.k_norm = (nn.LayerNorm(width // heads), nn.LayerNorm(width // heads)) if QK_NORM else (None, None)
        # PL4/PL5/AR5: piecewise-linear codes of the continuous pair features, a learned curve per head (zero at the start).
        self.pair_ple = nn.Parameter(torch.zeros(heads, ple_features)) if ple_features else None
        # AR6: output gate per channel, 1 + tanh(W token): exactly 1 at the start (W = 0); the candidate decides how much history to take.
        self.gate = nn.Linear(width, width) if gate else None
        if gate:
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)
        self.query, self.key, self.value, self.output = nn.Linear(width, width), nn.Linear(width, width), nn.Linear(width, width), nn.Linear(width, width)
        self.pair = nn.Parameter(torch.zeros(heads, pair_features))
        # AR1: the attention-weighted mean of the pair features of every head goes into the output too ("how similar is
        # what I look at"); zero at the start, so a warm start computes what the old model did.
        self.pair_value = nn.Linear(heads * pair_features, width) if pair_values else None
        if pair_values:
            nn.init.zeros_(self.pair_value.weight)
            nn.init.zeros_(self.pair_value.bias)

    def forward(self, tokens, history, history_padding, pairs, pairs_ple=None, temper=None):
        """pairs: [B, N, H, pair_features]; pairs_ple: [B, N, H, ple_features] or None; temper: [B, temper_bins] codes or None."""
        split = lambda value: value.unflatten(-1, (self.heads, -1)).transpose(1, 2)
        if isinstance(pairs, tuple):  # --fast-pairs: [B, F, N, H] features -> one matmul gives the bias already as [B, heads, N, H]
            plain, codes = pairs
            batch, _, count, width = plain.shape
            bias = torch.matmul(self.pair.to(plain.dtype), plain.flatten(2))
            if self.pair_ple is not None and codes is not None:
                bias = bias + torch.matmul(self.pair_ple.to(codes.dtype), codes.flatten(2))
            bias = bias.view(batch, self.heads, count, width)
        else:
            bias = torch.einsum("bnhf,kf->bknh", pairs, self.pair.to(pairs.dtype))
        if not isinstance(pairs, tuple) and self.pair_ple is not None and pairs_ple is not None:
            bias = bias + torch.einsum("bnhf,kf->bknh", pairs_ple, self.pair_ple.to(pairs_ple.dtype)).to(bias.dtype)
        query, key, value = split(self.query(tokens)), split(self.key(history)), split(self.value(history))
        if self.q_norm is not None:
            query, key = self.q_norm(query), self.k_norm(key)
        if self.temper is not None and temper is not None:  # PL10: content and bias logits scaled per feed and head
            # before the -inf mask: (-inf) * scale has a NaN gradient for the scale
            scale = torch.exp(temper.float() @ self.temper.float().t())[:, :, None, None]  # [B, heads, 1, 1]
            query, bias = query * scale.to(query.dtype), bias * scale.to(bias.dtype)
        bias = bias.masked_fill(history_padding[:, None, None, :], float("-inf"))
        if self.diff_lambda is not None and self.pair_value is None and self.mass is None and self.pointwise is None:  # DA1
            half = query.shape[-1] // 2
            first = F.scaled_dot_product_attention(query[..., :half], key[..., :half], value, attn_mask=bias, dropout_p=self.dropout if self.training else 0.0)
            pad = torch.zeros(history_padding.shape, dtype=query.dtype, device=query.device).masked_fill(history_padding, float("-inf"))[:, None, None, :]
            second = F.scaled_dot_product_attention(query[..., half:], key[..., half:], value, attn_mask=pad, dropout_p=self.dropout if self.training else 0.0)
            attended = first - self.diff_lambda.to(first.dtype)[None, :, None, None] * second
            attended = attended * torch.rsqrt(attended.float().square().mean(-1, keepdim=True) + 1e-6).to(attended.dtype) * self.diff_weight.to(attended.dtype)
            return self.output(attended.transpose(1, 2).flatten(-2))
        gate = (lambda flat: flat * (1 + torch.tanh(self.gate(tokens)))) if self.gate is not None else (lambda flat: flat)
        if self.pair_value is None:
            attended = F.scaled_dot_product_attention(query, key, value, attn_mask=bias, dropout_p=self.dropout if self.training else 0.0)
            out = self.output(gate(attended.transpose(1, 2).flatten(-2)))
            if self.mass is not None or self.pointwise is not None:
                logits = (query @ key.transpose(-1, -2)) / math.sqrt(query.shape[-1]) + bias  # [B, heads, N, H], -inf on padding
                if self.mass is not None:  # DIN: how much the history matches, not only what it is
                    out = out + self.mass(torch.logsumexp(logits.float(), dim=-1).transpose(1, 2).to(out.dtype))
                if self.pointwise is not None:  # HSTU: SiLU weights, no softmax, mean over the real events
                    keep = ~history_padding[:, None, None, :]
                    weights = F.silu(torch.where(keep, logits, torch.zeros_like(logits))) * keep
                    pooled = (weights @ value) / keep.sum(-1, keepdim=True).clamp_min(1)
                    out = out + self.pointwise(pooled.transpose(1, 2).flatten(-2).to(out.dtype))
            return out
        weights = torch.softmax((query @ key.transpose(-1, -2)) / math.sqrt(query.shape[-1]) + bias, dim=-1)  # [B, heads, N, H]
        attended = weights @ value
        pooled = torch.einsum("bknh,bnhf->bnkf", weights, pairs.to(weights.dtype)).flatten(-2)
        return self.output(gate(attended.transpose(1, 2).flatten(-2))) + self.pair_value(pooled.to(tokens.dtype))


class Block(nn.Module):
    """Candidates attend to each other, then to the history."""

    def __init__(self, width: int, heads: int, dropout: float, pair_features: int = 0, self_bias: bool = False, self_features: int = 2, ffn: int = 4, neighbour_features: int = 0, pair_values: bool = False,
                 ple_pair: int = 0, ple_self: int = 0, gate: bool = False, temper_bins: int = 0):
        super().__init__()
        # Line C: candidates also look at the items of similar users, with the same kind of pair features as for the history.
        self.neigh_biased = BiasedAttention(width, heads, dropout, neighbour_features) if neighbour_features else None
        self.norm_neigh = nn.LayerNorm(width) if neighbour_features else None
        self.biased = BiasedAttention(width, heads, dropout, pair_features, pair_values, ple_pair, gate, temper_bins, history=True) if pair_features else None
        # Candidate-candidate cosine and same category as a learned bias of the self-attention (duplicates, dense groups).
        self.self_biased = BiasedAttention(width, heads, dropout, self_features, ple_features=ple_self) if self_bias else None
        self.norm_self, self.norm_cross, self.norm_feed = nn.LayerNorm(width), nn.LayerNorm(width), nn.LayerNorm(width)
        self.attend_self = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.attend_cross = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.feed = nn.Sequential(nn.Linear(width, ffn * width), nn.GELU(), nn.Dropout(dropout), nn.Linear(ffn * width, width))
        self.dropout = nn.Dropout(dropout)
        self.drop_path = DROP_PATH

    def branch(self, value):
        """AR13: stochastic depth - in training a residual branch is dropped for whole feeds with probability p, kept ones scaled by 1/(1-p)."""
        value = self.dropout(value)
        if self.training and self.drop_path:
            keep = (torch.rand(value.shape[0], 1, 1, device=value.device) >= self.drop_path).to(value.dtype) / (1 - self.drop_path)
            value = value * keep
        return value

    def forward(self, tokens, padding, history, history_padding, pairs=None, isolate=False, candidate_pairs=None, near=None, near_padding=None, near_pairs=None, pairs_ple=None, self_ple=None, temper=None):
        if not isolate:  # isolate: candidates do not see each other (membership pretraining, see mixed_batch; --no-self)
            hidden = self.norm_self(tokens)
            if self.self_biased is not None:
                tokens = tokens + self.branch(self.self_biased(hidden, hidden, padding, candidate_pairs, self_ple))
            else:
                tokens = tokens + self.branch(self.attend_self(hidden, hidden, hidden, key_padding_mask=padding, need_weights=False)[0])
        hidden = self.norm_cross(tokens)
        if self.biased is not None:
            tokens = tokens + self.branch(self.biased(hidden, history, history_padding, pairs, pairs_ple, temper))
        else:
            tokens = tokens + self.branch(self.attend_cross(hidden, history, history, key_padding_mask=history_padding, need_weights=False)[0])
        if self.neigh_biased is not None:
            tokens = tokens + self.dropout(self.neigh_biased(self.norm_neigh(tokens), near, near_padding, near_pairs))
        return tokens + self.branch(self.feed(self.norm_feed(tokens)))


class CausalHistory(nn.Module):
    """DNX1 (1.12): pre-norm self-attention layers over [user token, event 0 (newest), ..., event L-1 (oldest)]. Event i
    attends to itself and to the valid OLDER events (j >= i); the user token only to itself (its vector may be built from
    the whole history). Output projections and the last feed-forward layers start at zero, so at the start it is the identity."""

    def __init__(self, width, heads, layers, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.layers = nn.ModuleList()
        for _ in range(layers):
            layer = nn.ModuleDict(dict(norm=nn.LayerNorm(width), qkv=nn.Linear(width, 3 * width), out=nn.Linear(width, width), norm_feed=nn.LayerNorm(width),
                                       feed=nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))))
            for zero in (layer["out"], layer["feed"][-1]):
                nn.init.zeros_(zero.weight)
                nn.init.zeros_(zero.bias)
            self.layers.append(layer)

    @staticmethod
    def allowed(history_padding):
        """[B, 1, L+1, L+1] bool, True = may attend: j >= i >= 1 and j a valid event, or j == i (every row keeps one key)."""
        size = history_padding.shape[1]
        index = torch.arange(size, device=history_padding.device)
        older = (index[None, :] >= index[:, None]) & (index[:, None] >= 1)
        return ((older[None] & ~history_padding[:, None, :]) | torch.eye(size, dtype=torch.bool, device=history_padding.device)[None])[:, None]

    def forward(self, history, allowed):
        for layer in self.layers:
            q, k, v = layer["qkv"](layer["norm"](history)).unflatten(-1, (3, self.heads, -1)).permute(2, 0, 3, 1, 4)
            attended = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, dropout_p=self.dropout if self.training else 0.0)
            history = history + layer["out"](attended.transpose(1, 2).flatten(-2))
            history = history + layer["feed"](layer["norm_feed"](history))
        return history


def dense_next_loss(states, events, valid, no_vector, index, query, target, scale):
    """DNX1: the causal state of event p (p >= 1) scores the item of event p-1 against the items at the same place p-1 of
    the other feeds of the batch (in-batch negatives; the same item index in another feed is not a negative). Mean
    cross-entropy over the valid (p, feed) pairs whose target has a vector; float32."""
    with torch.autocast("cuda", enabled=False):
        q = F.normalize(query(states[:, 2:].float()), dim=-1).transpose(0, 1)  # [L-1, B, D]: events 1..L-1 (index 0 = user token)
        t = F.normalize(target(events[:, :-1].float()), dim=-1).transpose(0, 1)  # [L-1, B, D]: their targets, events 0..L-2
        logits = scale.exp().clamp(max=50) * (q @ t.transpose(1, 2))  # [L-1, B (query feed), B (target feed)]
        usable = (valid[:, 1:] & ~no_vector[:, :-1]).transpose(0, 1)  # [L-1, B]: the query event exists, its target has a vector
        idx = index[:, :-1].transpose(0, 1)
        same = (idx[:, :, None] == idx[:, None, :]) & (idx[:, :, None] > 0)
        eye = torch.eye(logits.shape[1], dtype=torch.bool, device=logits.device)[None]
        blocked = (same & ~eye) | ~usable[:, None, :]
        logits = logits.masked_fill(blocked, -1e4)
        loss = -torch.diagonal(torch.log_softmax(logits, dim=-1), dim1=1, dim2=2)  # [L-1, B]
        weight = usable.float()
        return (loss * weight).sum() / weight.sum().clamp_min(1.0)


class Retrieval(nn.Module):
    """RT1 (24.11, public solution write-up: +0.0028 / +0.0038 with gated attention): every candidate looks at its `depth` most
    similar history items (by the cosine of the item vectors) and at what the user did with them. Keys: one projection
    128 -> 64 for candidates and events; logit = -|k_i - k_j|^2 + a cos + beta[type_j], softmax over the items and a sink
    slot that contributes nothing; value = LN(E_type + E_source + E_recency + MLP(k_i - k_j)); a zero-initialised output
    layer adds the result to the candidate token, so the block starts as a no-op."""

    def __init__(self, width: int, depth: int = 16, key: int = 64):
        super().__init__()
        self.depth = depth
        self.key = nn.Linear(128, key)
        self.cos_scale = nn.Parameter(torch.tensor(4.0))
        self.type_bias = nn.Embedding(32, 1)
        nn.init.zeros_(self.type_bias.weight)
        self.kind, self.source, self.recency = nn.Embedding(32, width), nn.Embedding(32, width), nn.Embedding(16, width)
        self.difference = nn.Sequential(nn.Linear(key, 128), nn.GELU(), nn.Linear(128, width))
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, width)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, items, events, usable, kind, source):
        """items [B, N, 128] and events [B, H, 128] unit vectors; usable [B, H] events with a vector inside the history."""
        depth = min(self.depth, events.shape[1])
        cosine = (items @ events.transpose(1, 2)).float().masked_fill(~usable[:, None, :], -4.0)
        best, index = cosine.topk(depth, dim=-1)  # [B, N, d]
        present = best > -2.0
        rows = torch.arange(items.shape[0], device=items.device)[:, None, None]
        key_i, key_h = self.key(items), self.key(events)
        difference = key_i[:, :, None, :] - key_h[rows, index]  # [B, N, d, K]
        kind_j, source_j = kind[rows, index].clamp(0, 31), source[rows, index].clamp(0, 31)
        logit = -difference.float().square().sum(-1) + self.cos_scale * best + self.type_bias(kind_j).squeeze(-1).float()
        logit = torch.cat([logit.masked_fill(~present, float("-inf")), torch.zeros_like(logit[..., :1])], dim=-1)  # the sink
        weight = torch.softmax(logit, dim=-1)[..., :depth]
        bucket = torch.log2(index.float() + 1).long().clamp(0, 15)  # 0 = the newest event
        value = self.norm(self.kind(kind_j) + self.source(source_j) + self.recency(bucket) + self.difference(difference))
        return self.out((weight[..., None].to(value.dtype) * value).sum(2))


class Ranker(nn.Module):
    def __init__(self, width=128, layers=3, heads=4, dropout=0.1, use_history=True, user_flag=False, norm_inputs=False, position_tower=False, position_dropout=0.0, end_bias=False, pos_exact=False, end_by_length=False, random_scope="",
                 history_layers=0, attention_bias=False, time_token=False, item_stats=False, f_flags=False, f_bins=0, mask_missing=False, collab=False, aux_position=False, item_memory=0, memory_width=MEMORY_WIDTH, memory_history=True, member=False,
                 pair_extra=False, pair_learned=False, self_bias=False, no_self=False, next_task=False, self_learned=False, pair_projections=1, ffn=4, user_stats=False, event_repeats=False, neighbour_items=False, clusters=0, cluster_pairs=False, feed_ranks=False, future=False, future_extra=False, domain=False, future_width=8, pair_asym=False, pair_typed=False, pair_category=False,
                 pair_values=False, cross_scalars=False, feed_history=False, interests=0, tail_bank=0, tail_tokens=16, pair_drop=0.0, ple="", pair_ple=False, self_ple=False, pair_position=False, ple_by_type=False, attention_gate=False, maxsim=0, history_temper=False, future_gate=False, history_stats=False, self_diff=0, category_film=False, feed_counts=False, user_mlp=False, kernel_pairs=False, second_pass=False, retrieval=0, regime_flag=False, history_f=False, neighbour_channels=2):
        super().__init__()
        self.width, self.pair_drop = width, pair_drop
        self.retrieval = Retrieval(width, retrieval) if retrieval else None
        self.pair_extra_flag = pair_extra
        self.vote_scales = {}
        self.use_history = use_history
        self.item_stats = item_stats  # item popularity in histories and feeds of earlier days, see item_stats.py
        self.unknown = nn.Embedding(2, width) if user_flag else None  # user_id == 0: the user is not identified
        # Additive position bias, training only: explains the click slope of the production order and is dropped at inference.
        self.position = nn.Embedding(EXACT_POSITIONS if pos_exact else POSITION_BUCKETS, 1) if position_tower else None
        self.position_dropout, self.pos_exact = position_dropout, pos_exact
        if position_tower:
            nn.init.zeros_(self.position.weight)
        # EB1 (26.11, the friendly team's recipe: +0.0016): additive bias by the place from the end of the feed among its
        # candidates (0 = last shown ... 7 = 8th and further), training only. The log of a train feed ends near the click (LT1).
        # EB3: a separate table per logging regime by the last shown place of the feed: <= 29 / exactly 30 / >= 31 (LT1)
        self.end_by_length = end_by_length
        # EB4: train pos of randomized feeds carries + RANDOM_MARK; the tables named in random_scope ("pos" or "both") get
        # gradients from those feeds only and are added without gradient on the production-ordered ones
        self.random_scope = random_scope
        self.end = nn.Embedding(END_BUCKETS * (3 if end_by_length else 1), 1) if end_bias else None
        if end_bias:
            nn.init.zeros_(self.end.weight)
        self.category = nn.Embedding(256, 16)
        self.kind = nn.Embedding(32, 16)
        self.source = nn.Embedding(32, 8)
        self.recency = nn.Embedding(HISTORY + 1, width)
        self.item = nn.Linear(128, width)
        self.f_flags, self.f_bins, self.mask_missing, self.collab = f_flags, f_bins, mask_missing, collab
        # Quantile edges of f1..f5 on train for the piecewise-linear encoding; filled by set_edges, stored with the weights.
        self.register_buffer("edges", torch.zeros(len(FLOATS), f_bins + 1))
        extra = stats_width(item_stats) + (len(BOUNDARIES) if f_flags else 0) + len(FLOATS) * f_bins + (collab + 1 if collab else 0)
        # Line K: a learned vector of the micro-category in the candidate and event tokens; K2: "same micro-category" as a pair feature.
        self.cluster = nn.Embedding(clusters + 1, 32) if clusters else None
        self.cluster_pairs = bool(clusters) and cluster_pairs
        if clusters:
            nn.init.normal_(self.cluster.weight, std=0.02)
            extra += 32
        # N1: the percentile of f1..f5, of the user cosine and of the history similarities inside the feed: val has lower absolute values (E2), ranks do not shift.
        self.feed_ranks = feed_ranks
        if feed_ranks:
            extra += len(FLOATS) + 1 + SIMILARITY_FEATURES
        # FF4: where the production counter f5 of the item went in other feeds of the split (future_f5.py), 8 inputs.
        self.future = future
        if future:
            extra += future_width + (16 if future_extra else 0)
        # FC1 (20.11): counts inside the feed that attention (a normalized average) hardly computes: candidates of the same
        # category (log, share of the feed) and near-duplicates in it (cosine > 0.9 and > 0.95), 4 scalars through the PLE.
        self.feed_counts = feed_counts
        if feed_counts:
            extra += 4
        # A5 (20.11): the user vector enters only through one Linear and the raw cosine. A residual MLP on the user token
        # (last layer zero = the old token at the start) and a learned user-candidate cosine (own projections 128 -> 32) as a scalar.
        self.user_deep = nn.Sequential(nn.Linear(128, width), nn.GELU(), nn.Linear(width, width)) if user_mlp else None
        self.user_projection = nn.Linear(128, 32, bias=False) if user_mlp else None
        self.user_item_projection = nn.Linear(128, 32, bias=False) if user_mlp else None
        if user_mlp:
            nn.init.zeros_(self.user_deep[2].weight)
            nn.init.zeros_(self.user_deep[2].bias)
            extra += 1
        # Trainable memory of frequent items (item_memory.py): what the clicks of train say about a particular item. Row 0 = no memory.
        self.memory = nn.Embedding(item_memory + 1, memory_width, padding_idx=0) if item_memory else None
        self.memory_history = bool(item_memory) and memory_history  # memory of the history items too: a near-fingerprint of the user
        if item_memory:
            nn.init.normal_(self.memory.weight, std=0.02)
            extra += memory_width
        # PL1-PL3: every scalar input gets its own embedding (PLE by quantile or tree bins, or periodic) -> Linear -> ReLU.
        self.ple, self.ple_capture = ple, None
        if ple:
            count = len(FLOATS) + 3 + SIMILARITY_FEATURES + extra
            self.register_buffer("ple_edges", torch.zeros(count, PLE_BINS + 1))
            self.register_buffer("ple_shift", torch.zeros(count))
            self.register_buffer("ple_scale", torch.ones(count))
            self.ple_frequency = nn.Parameter(torch.randn(count, PLE_BINS // 2)) if ple == "periodic" else None
            self.ple_weight = nn.Parameter(torch.randn(count, PLE_BINS, PLE_DIM) / math.sqrt(PLE_BINS))
            self.ple_bias = nn.Parameter(torch.zeros(count, PLE_DIM))
            extra += count * PLE_DIM
        # FiBiNET squeeze-excitation over the PLE fields: weight 2 * sigmoid(0) = 1 at the start
        self.field_se = nn.Sequential(nn.Linear(count, max(count // 4, 4)), nn.ReLU(), nn.Linear(max(count // 4, 4), count)) if ple and FIELD_SE else None
        if self.field_se is not None:
            nn.init.zeros_(self.field_se[2].weight)
            nn.init.zeros_(self.field_se[2].bias)
        self.regime_flag = regime_flag  # RG1: the RP4 posterior that the feed is randomly ordered (val / test: 1), a raw input of every candidate
        extra += 1 if regime_flag else 0
        self.candidate = nn.Sequential(nn.Linear(width + len(FLOATS) + 3 + 16 + SIMILARITY_FEATURES + extra, width), nn.GELU(), nn.Linear(width, width))
        self.event_repeats = event_repeats  # D2: how often the item of the event occurs in the history, and whether it has a strong event there
        self.event = nn.Sequential(nn.Linear(width + 16 + 16 + 8 + (1 if mask_missing else 0) + (memory_width if self.memory_history else 0) + (2 if event_repeats else 0) + (32 if clusters else 0) + (4 if history_stats else 0) + (6 if history_f else 0), width), nn.GELU(), nn.Linear(width, width))
        self.user = nn.Linear(128, width)
        # D1: a summary of the history added to the user token: how long, how varied, how much of it are feed clicks.
        self.history_user = nn.Linear(USER_STATS, width) if user_stats else None
        self.attention_bias = attention_bias
        # Pair features of the attention to history: cosine and same category, plus (pair_extra) cosine to type-1 events,
        # cosine to the 10 newest events, cosine above 0.7 and 0.85, same category among the 10 newest; plus (pair_learned)
        # the cosine after a learned projection of the raw item vectors, so the model can pick what "similar" means for a click.
        self.pair_extra, self.self_bias, self.no_self = pair_extra, self_bias, no_self
        # pair_projections learned spaces of 32 dimensions each (one output layer: 1 keeps the old weights loadable).
        self.pair_projections = pair_projections
        self.pair_projection = nn.Linear(128, 32 * pair_projections, bias=False) if pair_learned or self_learned else None
        self.pair_learned, self.self_learned = pair_learned, self_learned
        # A1: the learned similarity depends on the category - the projection of the raw vector is scaled by (1 + gamma) and
        # shifted by beta of the item's category (the candidate's and the event's own); zero at the start = the shared measure.
        self.category_film = nn.Embedding(256, 2 * 32 * pair_projections) if (category_film and pair_learned) else None
        if self.category_film is not None:
            nn.init.zeros_(self.category_film.weight)
        # Next-event task (next_batch): the candidates' f1..f5, popularity and votes are hidden, and this vector says so.
        self.hidden_flag = nn.Parameter(torch.zeros(width)) if next_task else None
        # Line P: the learned measure is symmetric (one projection for both sides): it says "similar", not "after this, that".
        # pair_asym: the events get their own projection (starts as a copy, so training begins at the symmetric measure).
        self.pair_projection_event = None
        if pair_asym:
            self.pair_projection_event = nn.Linear(128, 32 * pair_projections, bias=False)
            self.pair_projection_event.weight.data.copy_(self.pair_projection.weight.data)
        # pair_typed: the projected event is shifted by its type and source ("like what was contacted" apart from "like what was viewed").
        self.pair_kind = nn.Embedding(32, 32 * pair_projections) if pair_typed else None
        self.pair_source = nn.Embedding(32, 32 * pair_projections) if pair_typed else None
        if pair_typed:
            nn.init.zeros_(self.pair_kind.weight)
            nn.init.zeros_(self.pair_source.weight)
        # pair_category: a learned number for every (event category -> candidate category), low rank.
        self.pair_category_from = nn.Embedding(256, 16) if pair_category else None
        self.pair_category_to = nn.Embedding(256, 16) if pair_category else None
        if pair_category:
            nn.init.normal_(self.pair_category_from.weight, std=0.3)
            nn.init.normal_(self.pair_category_to.weight, std=0.3)
        pair_features = 2 + (6 if pair_extra else 0) + (pair_projections if pair_learned else 0) + (1 if pair_category else 0) + (1 if self.cluster_pairs else 0) + (2 if kernel_pairs else 0)
        # A2 (20.11): a learned nonlinear kernel instead of a cosine: GELU of the elementwise product of 16-dimensional
        # projections of the candidate and the event, then 2 numbers per pair (last layer zero = no change at the start).
        self.kernel_candidate = nn.Linear(128, 16, bias=False) if kernel_pairs else None
        self.kernel_event = nn.Linear(128, 16, bias=False) if kernel_pairs else None
        self.kernel_hidden = nn.Parameter(torch.zeros(16)) if kernel_pairs else None
        self.kernel_out = nn.Linear(16, 2, bias=False) if kernel_pairs else None
        if kernel_pairs:
            nn.init.zeros_(self.kernel_out.weight)
        self_features = 2 + (pair_projections if self_learned else 0) + (1 if self.cluster_pairs else 0)
        neighbour_features = (1 + (pair_projections if pair_learned else 0)) if neighbour_items else 0
        # PL4/AR5/PL5: PLE codes of the continuous pair features (raw and learned cosines, AR5 the event's place) for the attention bias.
        self.pair_ple, self.self_ple, self.pair_position, self.ple_by_type = pair_ple, self_ple, pair_position, ple_by_type
        self.register_buffer("cosine_edges", torch.linspace(-0.2, 1.0, PAIR_BINS + 1))
        self.register_buffer("place_edges", torch.linspace(0.0, 1.0, PAIR_BINS + 1))
        ple_pair = ((1 + (pair_projections if pair_learned else 0) + (1 if pair_position else 0) + (EVENT_GROUPS if ple_by_type else 0)) * PAIR_BINS) if (pair_ple or pair_position) else 0
        # PL9 (ideas 24/56/91): self_diff learned scalars s of every candidate (tanh of a projection of its PLE-embedded
        # scalar inputs); the candidate-candidate bias gets (s_i - s_j) * same category and PLE codes of s_i - s_j (bfloat16)
        # (a plain difference cancels in the softmax over j). All weights of the bias start at zero.
        self.self_diff = nn.Linear(count * PLE_DIM, self_diff) if (self_diff and ple and self_bias) else None
        self_features += self_diff if self.self_diff is not None else 0
        ple_self = (PAIR_BINS if self_ple else 0) + (self_diff * PAIR_BINS if self.self_diff is not None else 0)
        self.history_temper, self.history_stats = history_temper, history_stats
        self.history_f = history_f  # HF1
        self.future_gate = nn.Linear(2, future_width) if (future_gate and future) else None
        if self.future_gate is not None:
            nn.init.zeros_(self.future_gate.weight)
            nn.init.zeros_(self.future_gate.bias)
        self.blocks = nn.ModuleList(Block(width, heads, dropout, pair_features if attention_bias else 0, self_bias, self_features, ffn, neighbour_features, pair_values, ple_pair, ple_self, attention_gate, PAIR_BINS if history_temper else 0) for _ in range(layers))
        # AR7: late interaction - max over the history of learned cosines (maxsim projections of 32), added to the score with weights from zero.
        self.maxsim = maxsim
        self.maxsim_candidate = nn.Linear(128, 32 * maxsim, bias=False) if maxsim else None
        self.maxsim_event = nn.Linear(128, 32 * maxsim, bias=False) if maxsim else None
        self.maxsim_weight = nn.Parameter(torch.zeros(maxsim)) if maxsim else None
        # AR3: two DCN-v2 cross layers over the scalar inputs of the candidate (all but the item vector): explicit products
        # such as FF4 x f5 or votes x history length; their output enters the candidate token through a zero layer.
        scalars = len(FLOATS) + 3 + 16 + SIMILARITY_FEATURES + extra
        self.cross_norm = nn.LayerNorm(scalars) if cross_scalars else None
        self.cross = nn.ModuleList(nn.Linear(scalars, scalars) for _ in range(2)) if cross_scalars else None
        self.cross_out = nn.Linear(2 * scalars, width) if cross_scalars else None
        # AR2: before the blocks the history events look at the candidates of the feed (what is on offer); zero output at the start.
        self.feed_history = nn.MultiheadAttention(width, heads, batch_first=True) if feed_history else None
        self.norm_feed_history = nn.LayerNorm(width) if feed_history else None
        # AR4: learned queries pool the history into a few interest tokens; candidates look at them once before the blocks.
        self.interest_queries = nn.Parameter(torch.randn(interests, width) * 0.02) if interests else None
        self.interest_pool = nn.MultiheadAttention(width, heads, batch_first=True) if interests else None
        self.interest_read = nn.MultiheadAttention(width, heads, batch_first=True) if interests else None
        self.norm_interest = nn.LayerNorm(width) if interests else None
        # AR10 (30.11): two history banks - candidates attend (with the pair features) only to the user token and the `tail_bank`
        # newest events; the older events are pooled by `tail_tokens` learned queries, read once before the blocks.
        self.tail_bank = tail_bank
        self.tail_queries = nn.Parameter(torch.randn(tail_tokens, width) * 0.02) if tail_bank else None
        self.tail_pool = nn.MultiheadAttention(width, heads, batch_first=True) if tail_bank else None
        self.tail_read = nn.MultiheadAttention(width, heads, batch_first=True) if tail_bank else None
        self.norm_tail = nn.LayerNorm(width) if tail_bank else None
        for layer in [self.cross_out] + [attention.out_proj for attention in (self.feed_history, self.interest_read, self.tail_read) if attention is not None]:
            if layer is not None:
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)
        # Token of a neighbour item: its content, its score among the neighbours' histories and among their clicks; a null token so every feed has one.
        self.neighbour = nn.Sequential(nn.Linear(width + neighbour_channels, width), nn.GELU(), nn.Linear(width, width)) if neighbour_items else None  # NA1: 2 channels for items, 4 for neighbour events
        self.neighbour_null = nn.Parameter(torch.zeros(width)) if neighbour_items else None
        self.norm_neighbour = nn.LayerNorm(width) if neighbour_items and norm_inputs else None
        # Events of the history attend to each other before candidates look at them.
        self.history_encoder = None
        self.causal = CausalHistory(width, heads, CAUSAL_LAYERS, dropout) if CAUSAL_LAYERS else None  # DNX1
        self.dense_query = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width)) if CAUSAL_LAYERS and DENSE_NEXT else None
        self.dense_target = nn.Linear(128, width) if CAUSAL_LAYERS and DENSE_NEXT else None
        self.dense_scale = nn.Parameter(torch.tensor(math.log(10.0))) if CAUSAL_LAYERS and DENSE_NEXT else None
        self.dense_loss = None
        if history_layers:
            layer = nn.TransformerEncoderLayer(width, heads, 2 * width, dropout, batch_first=True, norm_first=True)
            self.history_encoder = nn.TransformerEncoder(layer, history_layers, enable_nested_tensor=False)
        self.hour, self.weekday = (nn.Embedding(24, width), nn.Embedding(7, width)) if time_token else (None, None)
        if time_token:
            nn.init.normal_(self.hour.weight, std=0.02)
            nn.init.normal_(self.weekday.weight, std=0.02)
        self.norm = nn.LayerNorm(width)
        self.score = nn.Linear(width, 1)
        # A7: second pass over the candidates that knows the preliminary score s0 (detached): one more candidate attention with
        # the bias features (s0_j - s0_i) x same category, s0_j - s0_i, same category, then a feed-forward; its own head adds
        # to the logits and starts at zero, so at the start the network is the base one.
        self.second = BiasedAttention(width, heads, dropout, 3) if second_pass else None
        self.second_norm = nn.LayerNorm(width) if second_pass else None
        self.second_feed = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, ffn * width), nn.GELU(), nn.Linear(ffn * width, width)) if second_pass else None
        self.second_score = nn.Linear(width, 1) if second_pass else None
        self.second_out_norm = nn.LayerNorm(width) if second_pass else None
        if second_pass:
            nn.init.zeros_(self.second_score.weight)
            nn.init.zeros_(self.second_score.bias)
            # A7b (22.11): the first A7 diverged in epoch 2 (train loss 4.75 -> 5.14, holdout -0.019); both residual branches start
            # at zero too and the head reads a normalised token
            for layer in (self.second.output, self.second_feed[-1]):
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)
        # Auxiliary target, training only: the place of the candidate in the production order (a trace of production signals we do not have).
        self.depth = nn.Linear(width, 1) if aux_position else None
        # N4: train vs val/test classifier on the mean candidate token, behind a gradient reversal.
        self.domain_head = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1)) if domain else None
        self.domain_logit = None
        self.predicted_depth = None
        # Membership head: is the candidate one of the feed own ones or mixed in from another feed (pretraining task).
        self.member = nn.Linear(width, 1) if member else None
        # Stable start: small embeddings and normalized tokens, so that no input drowns the others at initialization.
        self.norm_history = nn.LayerNorm(width) if norm_inputs else None
        self.norm_tokens = nn.LayerNorm(width) if norm_inputs else None
        if norm_inputs:
            for table in (self.category, self.kind, self.source, self.recency):
                nn.init.normal_(table.weight, std=0.02)

    def set_edges(self, floats: torch.Tensor) -> None:
        """Quantile edges from a sample of train values [rows, 5]."""
        quantiles = torch.linspace(0, 1, self.f_bins + 1, device=floats.device)
        self.edges.copy_(torch.quantile(floats.float(), quantiles, dim=0).T)

    @staticmethod
    def similarity(sims, valid, same, first):
        """Hand-made summaries of the cosine between candidates and history items, sims [B,N,H]."""
        low = torch.finfo(sims.dtype).min

        def top(mask):
            value = sims.masked_fill(~mask, low).amax(-1)
            return torch.where(mask.any(-1), value, torch.zeros_like(value))

        def mean(mask):
            return (sims * mask).sum(-1) / mask.sum(-1).clamp_min(1)

        every = valid[:, None, :].expand_as(sims)
        position = torch.arange(sims.shape[-1], device=sims.device)
        last3, last10, last50 = (every & (position < count) for count in (3, 10, 50))
        return torch.stack(
            [
                top(every), top(last3), top(last10), top(last50), mean(last10), mean(every),
                top(every & same), top(every & first[:, None, :]),
                mean(every) * 0 + valid.any(-1, keepdim=True),
                (same & every).sum(-1) / valid.sum(-1, keepdim=True).clamp_min(1),
                (same & last10).sum(-1) / last10.sum(-1).clamp_min(1),
                (same & last3).sum(-1) / last3.sum(-1).clamp_min(1),
            ],
            dim=-1,
        )

    def remembered(self, slots):
        """Memory vectors; in training 30% are hidden, so the model keeps working for items it has no memory of."""
        vectors = self.memory(slots)
        if self.training:
            vectors = vectors * (torch.rand(slots.shape, device=slots.device) >= MEMORY_DROPOUT)[..., None]
        return vectors

    def forward(self, batch, isolate=False):
        items = F.normalize(batch["item"].float(), dim=-1)
        users = F.normalize(batch["user"].float(), dim=-1)
        events = F.normalize(batch["history_item"].float(), dim=-1)
        length = batch["history_length"]
        position = torch.arange(events.shape[1], device=events.device)
        valid = position[None, :] < length[:, None]
        if not self.use_history:
            valid = valid & False
        no_vector = (batch["history_item"] == 0).all(-1)  # the item of the event is not in the embedding table
        if "summary" in batch and not self.attention_bias and self.use_history:
            summary = batch["summary"].float()  # computed once per split, see Split.summaries
        else:
            same = batch["category"][:, :, None] == batch["history_category"][:, None, :]
            sims = items @ events.transpose(1, 2)
            summary = self.similarity(sims, valid & ~no_vector if self.mask_missing else valid, same, batch["history_type"] == 1)
        cosine = (items * users[:, None, :]).sum(-1, keepdim=True)
        missing = (batch["item"] == 0).all(-1, keepdim=True)
        candidate = torch.cat([self.item(items), batch["floats"], cosine, missing, cosine * 0 + (torch.log1p(own_size(batch))[:, None, None] / 6 if OWN_SIZE else torch.log1p(batch["width"].float())[:, None, None] / 6 if "width" in batch else math.log1p(items.shape[1]) / 6), self.category(batch["category"] + 128), summary], dim=-1)
        if self.cluster is not None:
            candidate = torch.cat([candidate, self.cluster(batch["cluster"]).to(candidate.dtype)], dim=-1)
        if self.feed_ranks:
            real = batch["mask"]
            values = torch.cat([batch["floats"].float(), cosine.float(), summary.float()], dim=-1)
            count = (real.sum(-1, keepdim=True) - 1).clamp_min(1)
            # Share of the feed's candidates with a smaller value (ties do not count), one feature at a time to keep the memory small.
            ranks = [((values[:, None, :, column] < values[:, :, None, column]) & real[:, None, :]).sum(-1) / count for column in range(values.shape[-1])]
            candidate = torch.cat([candidate, torch.stack(ranks, dim=-1).to(candidate.dtype)], dim=-1)
        if self.item_stats:
            candidate = torch.cat([candidate, batch["stats"].float() / 4], dim=-1)
        if self.future:
            future = batch["future"].to(candidate.dtype).clamp(-4, 4)
            if self.future_gate is not None:  # AR12: FF4 columns scaled by 1 + tanh(W [log history length, log feed width, 1]); 1 at the start
                width_input = torch.log1p(own_size(batch)) / 6 if OWN_SIZE else torch.log1p(batch["width"].float()) / 6 if "width" in batch else torch.full_like(batch["history_length"].float(), math.log1p(items.shape[1]) / 6)
                context = torch.stack([torch.log1p(batch["history_length"].float().clamp_min(0)) / math.log1p(HISTORY), width_input], dim=-1)  # the next-event pass gives -1 to feeds without history
                future = future * (1 + torch.tanh(self.future_gate(context)))[:, None, :].to(future.dtype)
            candidate = torch.cat([candidate, future], dim=-1)
        if self.feed_counts:  # FC1
            real = batch["mask"]
            same_feed = (batch["category"][:, :, None] == batch["category"][:, None, :]) & real[:, None, :]  # not `same`: that name is the candidate-event mask used below
            cosine_feed = items @ items.transpose(1, 2)
            in_category = same_feed.sum(-1).float()
            near = [((cosine_feed > level) & same_feed).sum(-1).float().sub(1).clamp_min(0) for level in (0.9, 0.95)]  # the candidate itself has cosine 1
            counts = torch.stack([torch.log1p(in_category) / 4, in_category / real.sum(-1, keepdim=True).float().clamp_min(1), torch.log1p(near[0]) / 4, torch.log1p(near[1]) / 4], dim=-1)
            candidate = torch.cat([candidate, counts.to(candidate.dtype)], dim=-1)
        if self.user_projection is not None:  # A5: learned user-candidate cosine
            user_side = F.normalize(self.user_projection(users), dim=-1)
            item_side = F.normalize(self.user_item_projection(items), dim=-1)
            candidate = torch.cat([candidate, (item_side * user_side[:, None, :]).sum(-1, keepdim=True).to(candidate.dtype)], dim=-1)
        if self.collab:
            # Votes of users with a similar history (collab.py): the score, a "has votes" flag, the number of voters.
            votes = batch["collab"].float()
            scale = self.vote_scales.get((votes.shape[-1], votes.device))  # cached: a host-to-device copy is not allowed inside a CUDA graph
            if scale is None:
                scale = self.vote_scales[(votes.shape[-1], votes.device)] = votes.new_tensor(([4.0, 8.0, 4.0, 4.0, 4.0] + [1.0] * votes.shape[-1])[: votes.shape[-1]])  # columns after the fifth (neighbours.py) are already in [0, 1]
            candidate = torch.cat([candidate, votes / scale, (votes[..., :1] > 0).to(candidate.dtype)], dim=-1)
        if self.memory is not None:
            candidate = torch.cat([candidate, self.remembered(batch["slot"]).to(candidate.dtype)], dim=-1)
        if self.f_flags:
            flags = [(batch["floats"][..., column] - value).abs() < 1e-4 for column, value in BOUNDARIES]
            candidate = torch.cat([candidate, torch.stack(flags, dim=-1).to(candidate.dtype)], dim=-1)
        if self.f_bins:
            # Piecewise-linear encoding: how far the value has gone through every quantile bin, 0..1.
            low, high = self.edges[:, :-1], self.edges[:, 1:]
            encoded = ((batch["floats"][..., None] - low) / (high - low).clamp_min(1e-6)).clamp(0, 1)
            candidate = torch.cat([candidate, encoded.flatten(-2).to(candidate.dtype)], dim=-1)
        if self.ple:
            tail = candidate[..., self.width:].float()
            scalars = torch.cat([tail[..., :8], tail[..., 24:]], dim=-1)  # without the category embedding
            if self.ple_capture is not None:  # calibration pass: keep the values of the real candidates
                self.ple_capture.append((scalars[batch["mask"]].cpu(), batch["target"][batch["mask"]].float().cpu()))
            if self.ple_frequency is None:
                low, high = self.ple_edges[:, :-1], self.ple_edges[:, 1:]
                encoded = ((scalars[..., None] - low) / (high - low).clamp_min(1e-6)).clamp(0, 1)
            else:
                angle = 2 * math.pi * self.ple_frequency * ((scalars - self.ple_shift) / self.ple_scale)[..., None]
                encoded = torch.cat([torch.sin(angle), torch.cos(angle)], dim=-1)
            embedded = F.relu(torch.einsum("bnfk,fkd->bnfd", encoded, self.ple_weight.float()) + self.ple_bias.float())
            if self.field_se is not None:  # FiBiNET: which input fields matter for this candidate
                embedded = embedded * (2 * torch.sigmoid(self.field_se(embedded.mean(-1))))[..., None]
            ple_embedded = embedded
            candidate = torch.cat([candidate, embedded.flatten(-2).to(candidate.dtype)], dim=-1)
        if self.regime_flag:  # RG1: feeds without the column (val, test) are random-order feeds
            regime = batch["regime"].to(candidate.dtype) if "regime" in batch else torch.ones(len(candidate), dtype=candidate.dtype, device=candidate.device)
            candidate = torch.cat([candidate, regime[:, None, None].expand(-1, candidate.shape[1], 1)], dim=-1)
        tokens = self.candidate(candidate)
        if self.retrieval is not None:  # RT1: the nearest history items of every candidate
            tokens = tokens + self.retrieval(items, events, valid & ~no_vector, batch["history_type"].long(), batch["history_source"].long()).to(tokens.dtype)
        if self.cross is not None:
            start = self.cross_norm(candidate[..., self.width:].float())
            layer, crossed = start, []
            for cross in self.cross:
                layer = start * cross(layer) + layer
                crossed.append(layer - start)
            tokens = tokens + self.cross_out(torch.cat(crossed, dim=-1)).to(tokens.dtype)
        if "hidden" in batch and self.hidden_flag is not None:
            tokens = tokens + self.hidden_flag.to(tokens.dtype)
        event = torch.cat([self.item(events), self.category(batch["history_category"] + 128), self.kind(batch["history_type"].clamp(0, 31)), self.source(batch["history_source"].clamp(0, 31))], dim=-1)
        if self.mask_missing:
            event = torch.cat([event, no_vector[..., None].to(event.dtype)], dim=-1)
        if self.memory_history:
            event = torch.cat([event, self.remembered(batch["history_slot"]).to(event.dtype)], dim=-1)
        if self.cluster is not None:
            event = torch.cat([event, self.cluster(batch["history_cluster"]).to(event.dtype)], dim=-1)
        if self.history_stats:  # AR8: log1p counts of the event's item (history events, shows; 7-day window and all days)
            event = torch.cat([event, batch["history_stats"].to(event.dtype) / 4], dim=-1)
        if self.history_f:  # HF1: item-level f1..f5 of the event's item and log1p(its candidate rows) / 6; 0 = unknown
            event = torch.cat([event, batch["history_f"].to(event.dtype)], dim=-1)
        if self.event_repeats or self.history_user is not None:
            index = batch["history_index"]
            known = valid & (index > 0)
            repeated = (index[:, :, None] == index[:, None, :]) & known[:, :, None] & known[:, None, :]
            repeats = repeated.sum(-1).float()  # the event itself included
        if self.event_repeats:
            strong = (repeated & (batch["history_type"] != 1)[:, None, :]).any(-1)
            event = torch.cat([event, torch.log1p((repeats - 1).clamp_min(0))[..., None].to(event.dtype), strong[..., None].to(event.dtype)], dim=-1)
        history = self.event(event) + self.recency(position)[None]
        # The user vector is the first history token, so a user without events still has something to attend to.
        user = self.user(users)
        if self.user_deep is not None:  # A5
            user = user + self.user_deep(users).to(user.dtype)
        if self.history_user is not None:
            count = valid.sum(-1).float().clamp_min(1)
            distinct = (known.float() / repeats.clamp_min(1)).sum(-1)
            categories = torch.zeros(len(valid), 256, device=valid.device).scatter_reduce_(1, (batch["history_category"] + 128).clamp(0, 255).long(), valid.float(), "amax").sum(-1)
            feedlike = (valid & (batch["history_type"] == 1) & (batch["history_source"] == 1)).sum(-1) / count
            strong_share = (valid & (batch["history_type"] != 1)).sum(-1) / count
            summary_user = torch.stack([torch.log1p(valid.sum(-1).float()) / 6, distinct / count, categories / count, feedlike, strong_share,
                                        (valid & ~known).sum(-1) / count, torch.log1p(categories) / 6], dim=-1)
            user = user + self.history_user(summary_user.to(user.dtype))
        if self.unknown is not None:
            user = user + self.unknown(batch["unknown"].long())
        if self.hour is not None:
            user = user + self.hour(batch["clock"][:, 0].long()) + self.weekday(batch["clock"][:, 1].long())
        history = torch.cat([user[:, None, :], history], dim=1)
        if self.norm_history is not None:
            history, tokens = self.norm_history(history), self.norm_tokens(tokens)
        history_padding = F.pad(~valid, (1, 0), value=False)
        if self.history_encoder is not None:
            history = self.history_encoder(history, src_key_padding_mask=history_padding)
        if self.causal is not None:  # DNX1
            history = self.causal(history, CausalHistory.allowed(history_padding))
            if self.dense_query is not None and self.training and "hidden" not in batch:
                self.dense_loss = dense_next_loss(history, events, valid, no_vector, batch["history_index"], self.dense_query, self.dense_target, self.dense_scale)
        padding = ~batch["mask"]
        if self.feed_history is not None:
            hidden = self.norm_feed_history(history)
            history = history + self.feed_history(hidden, tokens, tokens, key_padding_mask=padding, need_weights=False)[0]
        if self.interest_queries is not None:
            queries = self.interest_queries.to(history.dtype)[None].expand(len(history), -1, -1)
            interests = self.interest_pool(queries, history, history, key_padding_mask=history_padding, need_weights=False)[0]
            tokens = tokens + self.interest_read(self.norm_interest(tokens), interests, interests, need_weights=False)[0]
        if self.tail_queries is not None:  # AR10
            recent = (position < self.tail_bank)[None, :].expand(len(history), -1)
            # pooling keys: the user token (always, so no row is fully masked) and the older events
            pool_mask = history_padding | F.pad(recent, (1, 0), value=False)
            queries = self.tail_queries.to(history.dtype)[None].expand(len(history), -1, -1)
            tail = self.tail_pool(queries, history, history, key_padding_mask=pool_mask, need_weights=False)[0]
            tokens = tokens + self.tail_read(self.norm_tail(tokens), tail, tail, need_weights=False)[0]
            history_padding = history_padding | F.pad(~recent, (1, 0), value=False)  # the blocks see the user token + the recent bank
        # Pair features for the attention bias: cosine and same category; zeros for the user token.
        pairs, candidate_pairs, pairs_ple, self_ple = None, None, None, None
        if self.attention_bias:
            features = [sims, same.to(sims.dtype)]
            if self.pair_extra:
                recent = (position < 10)[None, None, :]
                first = (batch["history_type"] == 1)[:, None, :]
                # Type 1 from source 1 is how the clicks of a feed show up in later histories (DG4: 65% of them, 36% of events).
                feedlike = ((batch["history_type"] == 1) & (batch["history_source"] == 1))[:, None, :]
                features += [sims * first, sims * feedlike, sims * recent, (sims > 0.7).to(sims.dtype), (sims > 0.85).to(sims.dtype), (same & recent).to(sims.dtype)]
            if self.pair_learned:
                own_projected = self.pair_projection(items)
                projected = (self.pair_projection if self.pair_projection_event is None else self.pair_projection_event)(events)
                if self.category_film is not None:  # A1
                    scale, shift = self.category_film(batch["category"] + 128).to(own_projected.dtype).chunk(2, dim=-1)
                    own_projected = own_projected * (1 + scale) + shift
                    scale, shift = self.category_film(batch["history_category"] + 128).to(projected.dtype).chunk(2, dim=-1)
                    projected = projected * (1 + scale) + shift
                left = F.normalize(own_projected.unflatten(-1, (self.pair_projections, -1)), dim=-1)
                if self.pair_kind is not None:
                    projected = projected + self.pair_kind(batch["history_type"].clamp(0, 31)).to(projected.dtype) + self.pair_source(batch["history_source"].clamp(0, 31)).to(projected.dtype)
                right = F.normalize(projected.unflatten(-1, (self.pair_projections, -1)), dim=-1)
                features += list(torch.einsum("bnkd,bhkd->bnhk", left, right).to(sims.dtype).unbind(-1))
            if self.kernel_out is not None:  # A2
                own_k = F.normalize(self.kernel_candidate(items), dim=-1) * 4
                event_k = F.normalize(self.kernel_event(events), dim=-1) * 4
                hidden_k = F.gelu(own_k[:, :, None, :].to(sims.dtype) * event_k[:, None, :, :].to(sims.dtype) + self.kernel_hidden.to(sims.dtype))
                features += list(self.kernel_out(hidden_k).to(sims.dtype).unbind(-1))
            if self.pair_category_to is not None:
                move = torch.einsum("bnd,bhd->bnh", self.pair_category_to(batch["category"] + 128), self.pair_category_from(batch["history_category"] + 128))
                features.append(move.to(sims.dtype))
            if self.cluster_pairs:
                features.append(((batch["cluster"][:, :, None] == batch["history_cluster"][:, None, :]) & (batch["cluster"][:, :, None] > 0)).to(sims.dtype))
            fast = FAST_PAIRS and not self.pair_drop and self.blocks[0].biased is not None and self.blocks[0].biased.pair_value is None
            right = (-(events.shape[1] + 1)) % 8 if fast else 0  # the user token first, then pad the history to a multiple of 8
            pairs = F.pad(torch.stack(features, dim=1), (1, right)) if fast else F.pad(torch.stack(features, dim=-1), (0, 0, 1, 0))
            if self.pair_ple or self.pair_position:
                # Uniform bins: code_b = clamp(t - b, 0, 1) with t = (value - first edge) / bin width. PairCodes builds the
                # codes in the compute dtype and keeps only t for the backward pass (no float32 copies per bin).
                scaled = lambda value, edges: (value - edges[0]) / (edges[1] - edges[0])
                first_learned = 2 + (6 if self.pair_extra_flag else 0)
                continuous = [features[0]] + (features[first_learned : first_learned + self.pair_projections] if self.pair_learned else [])
                values = [scaled(value.float(), self.cosine_edges) for value in continuous]
                if self.pair_position:
                    place = (torch.log1p(position.float()) / math.log1p(events.shape[1]))[None, None, :].expand_as(features[0])
                    values.append(scaled(place, self.place_edges))
                if self.ple_by_type:  # PL7: a curve of the cosine per event group on top of the shared one; t = 0 gives all-zero codes
                    kind, source = batch["history_type"], batch["history_source"]
                    groups = [(kind == 1) & (source == 1), (kind == 1) & (source != 1), kind != 1]
                    values += [values[0] * group[:, None, :].to(values[0].dtype) for group in groups]
                if fast:
                    pairs_ple = PairCodesMajor.apply(F.pad(torch.stack(values, dim=1), (1, right)), PAIR_BINS, sims.dtype)
                else:
                    pairs_ple = PairCodes.apply(F.pad(torch.stack(values, dim=-1), (0, 0, 1, 0)), PAIR_BINS, sims.dtype)  # padded t = 0: all codes 0
            if self.training and self.pair_drop:  # TR3: some candidate-event pairs lose all their pair features
                pairs = pairs * (torch.rand(pairs.shape[:-1], device=pairs.device) >= self.pair_drop)[..., None].to(pairs.dtype)
            if fast:  # history tokens padded like the pairs; the padded keys are masked
                pairs, pairs_ple = (pairs, pairs_ple), None
                history = F.pad(history, (0, 0, 0, right))
                history_padding = F.pad(history_padding, (0, right), value=True)
        if self.self_bias:
            candidate_features = [items @ items.transpose(1, 2), (batch["category"][:, :, None] == batch["category"][:, None, :]).to(items.dtype)]
            if self.self_learned:  # PF6: the learned cosine between candidates too
                own = F.normalize(self.pair_projection(items).unflatten(-1, (self.pair_projections, -1)), dim=-1)
                candidate_features += list(torch.einsum("bnkd,bmkd->bnmk", own, own).to(items.dtype).unbind(-1))
            if self.cluster_pairs:
                candidate_features.append(((batch["cluster"][:, :, None] == batch["cluster"][:, None, :]) & (batch["cluster"][:, :, None] > 0)).to(items.dtype))
            self_values = []
            if self.self_ple:
                self_values.append((candidate_features[0].float() - self.cosine_edges[0]) / (self.cosine_edges[1] - self.cosine_edges[0]))
            if self.self_diff is not None:  # PL9
                level = torch.tanh(self.self_diff(ple_embedded.flatten(-2)).float())  # [B, N, K]
                diff = level[:, :, None, :] - level[:, None, :, :]  # [B, N, N, K]
                same_category = candidate_features[1].float()[..., None]
                candidate_features += list((diff * same_category).to(items.dtype).unbind(-1))
                self_values += list(((diff + 2) / 4 * PAIR_BINS).unbind(-1))
            candidate_pairs = torch.stack(candidate_features, dim=-1)
            if self_values:
                # PairCodes: same codes clamp(t - b, 0, 1), no float32 copy per bin kept for the backward pass (PL4 + PL5 paged on 16 GB)
                self_ple = PairCodes.apply(torch.stack(self_values, dim=-1), PAIR_BINS, torch.bfloat16 if self.self_diff is not None else items.dtype)
        near, near_padding, near_pairs = None, None, None
        if self.neighbour is not None:
            vectors = F.normalize(batch["neigh_item"].float(), dim=-1)
            near = self.neighbour(torch.cat([self.item(vectors), batch["neigh_score"].to(tokens.dtype) / 4], dim=-1))
            near = torch.cat([self.neighbour_null.to(near.dtype)[None, None, :].expand(len(near), 1, -1), near], dim=1)
            if self.norm_neighbour is not None:
                near = self.norm_neighbour(near)
            near_padding = F.pad(~batch["neigh_valid"], (1, 0), value=False)
            near_features = [items @ vectors.transpose(1, 2)]
            if self.pair_learned:
                own = F.normalize(self.pair_projection(items).unflatten(-1, (self.pair_projections, -1)), dim=-1)
                other = F.normalize(self.pair_projection(vectors).unflatten(-1, (self.pair_projections, -1)), dim=-1)
                near_features += list(torch.einsum("bnkd,bmkd->bnmk", own, other).unbind(-1))
            near_pairs = F.pad(torch.stack([feature.to(tokens.dtype) for feature in near_features], dim=-1), (0, 0, 1, 0))
        temper = None
        if self.history_temper:  # PL10: codes of log1p(history length) / log1p(HISTORY) in PAIR_BINS uniform bins
            t = torch.log1p(batch["history_length"].float().clamp(0, HISTORY)) / math.log1p(HISTORY) * PAIR_BINS
            temper = (t[:, None] - torch.arange(PAIR_BINS, device=t.device)[None, :]).clamp(0, 1)
        for block in self.blocks:
            tokens = block(tokens, padding, history, history_padding, pairs, isolate or self.no_self, candidate_pairs, near, near_padding, near_pairs, pairs_ple, self_ple, temper)
        second = None
        if self.second is not None and not isolate:  # A7
            with torch.autocast("cuda", enabled=False):
                s0 = self.score(self.norm(tokens.float())).squeeze(-1).detach()
            diff = (s0[:, None, :] - s0[:, :, None]).clamp(-8, 8) / 4  # [B, query i, key j]
            same = (batch["category"][:, :, None] == batch["category"][:, None, :]).float()
            features_ = torch.stack([diff * same, diff, same], dim=-1).to(tokens.dtype)
            hidden_ = self.second_norm(tokens)
            second = tokens + self.second(hidden_, hidden_, padding, features_)
            second = second + self.second_feed(second)
        late = None
        if self.maxsim:  # AR7
            own = F.normalize(self.maxsim_candidate(items).unflatten(-1, (self.maxsim, -1)), dim=-1)
            other = F.normalize(self.maxsim_event(events).unflatten(-1, (self.maxsim, -1)), dim=-1)
            scores = torch.einsum("bnkd,bhkd->bnhk", own, other).float().masked_fill(~valid[:, None, :, None], -2.0)
            late = (scores.amax(2).clamp_min(-1.0) * valid.any(-1)[:, None, None]) @ self.maxsim_weight.float()
        # The head runs in float32: bfloat16 logits have 8 bits of mantissa and tie about a fifth of the candidates.
        with torch.autocast("cuda", enabled=False):
            hidden = self.norm(tokens.float())
            if isolate:
                return self.member(hidden).squeeze(-1)
            logits = self.score(hidden).squeeze(-1)
            if second is not None:
                logits = logits + self.second_score(self.second_out_norm(second.float())).squeeze(-1)
            if late is not None:
                logits = logits + late
            if self.depth is not None and self.training:
                self.predicted_depth = self.depth(hidden).squeeze(-1)
            if self.domain_head is not None and self.training:
                real = batch["mask"].float()[..., None]
                pooled = (hidden * real).sum(1) / real.sum(1).clamp_min(1)
                self.domain_logit = self.domain_head(GradReverse.apply(pooled)).squeeze(-1)
            if (self.position is not None or self.end is not None) and self.training and "pos" in batch:
                bias = torch.zeros_like(logits)
                pos = batch["pos"]
                if self.random_scope:
                    randomized = pos >= RANDOM_MARK
                    pos = pos - RANDOM_MARK * randomized.long()
                    only_random = lambda value: torch.where(randomized, value, value.detach())
                if self.position is not None:
                    place = pos.clamp_max(TOWER_CAP) if TOWER_CAP else pos
                    value = self.position(place.clamp(0, EXACT_POSITIONS - 1) if self.pos_exact else position_bucket(place)).squeeze(-1).to(logits.dtype)
                    bias = bias + (only_random(value) if self.random_scope else value)
                if self.end is not None:
                    cell = end_places(pos, batch["mask"])
                    if self.end_by_length:
                        last = pos.masked_fill(~batch["mask"], -1).amax(-1, keepdim=True)
                        cell = cell + END_BUCKETS * ((last >= 30).long() + (last >= 31).long())
                    value = self.end(cell).squeeze(-1).to(logits.dtype)
                    bias = bias + (only_random(value) if self.random_scope == "both" else value)
                if self.position_dropout:  # hide the position for some feeds, so relevance is not pushed into the tower
                    bias = bias * (torch.rand(len(bias), 1, device=bias.device) >= self.position_dropout)
                logits = logits + bias
            return logits


def listwise_depth_loss(predicted, batch, temperature: float = 10.0):
    """AUX1 (23.11, public solution write-up: +0.0024 / +0.0027 over the regression form): the auxiliary head learns the production
    order listwise - cross-entropy of its softmax inside the feed toward softmax(-pos / 10). Train feeds only (they have pos);
    the head is not used at inference, it shapes the shared trunk."""
    mask = batch["mask"]
    pos, keep = unmark_random(batch["pos"], mask)
    wanted = torch.softmax((-pos.float() / temperature).masked_fill(~mask, float("-inf")), dim=-1).masked_fill(~mask, 0)
    log_probability = F.log_softmax(predicted.float().masked_fill(~mask, float("-inf")), dim=-1).masked_fill(~mask, 0)
    return (-(wanted * log_probability).sum(-1) * keep).sum() / keep.sum().clamp_min(1.0)


def unmark_random(pos, mask):
    """AUXR1 (1.12, --aux-skip-random): train feeds the RP4 detector calls randomized carry pos + RANDOM_MARK. Returns the
    unmarked pos and a float [feeds] weight that is 0 for those feeds (their display order says nothing about production)."""
    marked = (pos >= RANDOM_MARK) & mask
    return torch.where(pos >= RANDOM_MARK, pos - RANDOM_MARK, pos), (~marked.any(-1)).float()


def listwise_depth_loss_weighted(predicted, batch, feed_weight, temperature: float = 10.0):
    """AUX1 under CUDA graphs (30.11): listwise_depth_loss with finite masking (padded dummy feeds have no candidate: -inf would
    give NaN gradients) and a mean over the real feeds (feed_weight = 0 for the dummy ones)."""
    mask = batch["mask"]
    pos, keep = unmark_random(batch["pos"], mask)
    feed_weight = feed_weight * keep
    wanted = torch.softmax((-pos.float() / temperature).masked_fill(~mask, -1e4), dim=-1) * mask
    log_probability = F.log_softmax(predicted.float().masked_fill(~mask, -1e4), dim=-1)
    per_feed = -(wanted * log_probability * mask).sum(-1)
    return (per_feed * feed_weight).sum() / feed_weight.sum().clamp_min(1e-6)


def depth_loss(predicted, batch):
    """MSE between the auxiliary head and the production rank of the candidate inside its feed (0 = top, 1 = bottom)."""
    mask = batch["mask"]
    position = batch["pos"].float().masked_fill(~mask, float("inf"))
    rank = position.argsort(-1).argsort(-1).float()
    depth = rank / (mask.sum(-1, keepdim=True) - 1).clamp_min(1)
    return (torch.square(predicted.float() - depth) * mask).sum() / mask.sum()


CANDIDATE_FIELDS = ("floats", "category", "item", "stats", "collab", "slot", "target", "pos", "shift", "future")
SPECIFIC_FIELDS = ("stats", "collab", "future")  # computed for this feed's user and day: zeroed in membership batches, they would give the answer away


NEIGH_SOURCE = "neigh"  # S1: "oldh" = old history of the user (old_history.py) in the neighbour block
MEMBER_HARD = False  # S5: foreign candidates of the same category as the own ones


def hard_sources(batch: dict, source: torch.Tensor, place: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """For every own candidate, a candidate of another feed of the batch with the same category (random ones stay where none)."""
    mask = batch["mask"]
    feed, slot = mask.nonzero(as_tuple=True)
    category = batch["category"][feed, slot]
    order = torch.argsort(category)
    ordered = category[order]
    start = torch.searchsorted(ordered, category, right=False)
    stop = torch.searchsorted(ordered, category, right=True)
    pick = order[(start + (torch.rand(len(feed), device=mask.device) * (stop - start)).long()).clamp_max(len(feed) - 1)]
    good = feed[pick] != feed
    source, place = source.clone(), place.clone()
    source[feed[good], slot[good]] = feed[pick][good]
    place[feed[good], slot[good]] = slot[pick][good]
    return source, place


def mixed_batch(batch: dict) -> tuple[dict, torch.Tensor]:
    """Membership task: the feed's own candidates plus as many candidates taken at random from the other feeds of the batch.

    Target 1 for the own ones. The similarity summaries are recomputed against this feed's history (the cached ones belong
    to the source feed), and the feed-specific inputs are zeroed for everyone.
    """
    mask = batch["mask"]
    feeds, width = mask.shape
    sizes = mask.sum(-1)
    source = (torch.arange(feeds, device=mask.device)[:, None] + torch.randint(1, max(feeds, 2), (feeds, width), device=mask.device)) % feeds
    place = (torch.rand(feeds, width, device=mask.device) * sizes[source]).long()
    if MEMBER_HARD:
        source, place = hard_sources(batch, source, place)
    mixed = {name: value for name, value in batch.items() if name not in CANDIDATE_FIELDS and name not in ("summary", "rows", "mask")}
    for name in CANDIDATE_FIELDS:
        if name in batch:
            own = batch[name]
            if name in SPECIFIC_FIELDS:
                own = torch.zeros_like(own)
            mixed[name] = torch.cat([own, own[source, place]], dim=1)
    mixed["mask"] = torch.cat([mask, mask], dim=1)
    member = torch.cat([mask, torch.zeros_like(mask)], dim=1).float()
    return mixed, member


def member_loss(model, batch: dict) -> torch.Tensor:
    mixed, member = mixed_batch(batch)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(mixed, isolate=True)
    mask = mixed["mask"]
    return F.binary_cross_entropy_with_logits(logits.float()[mask], member[mask])


def augment(batch: dict, thin_candidates: float, hide_votes: float, hide_stats: float, thin_history: float) -> dict:
    """Training-time changes of the feed (plan block 3), so the model does not lean on what differs between train and test.

    thin_candidates: each feed keeps a random share in [thin_candidates, 1] of its non-clicked candidates (train feeds are
    a production selection, val and test a wider set: the feed context should not be learned as fixed).
    hide_votes, hide_stats: share of feeds whose similar-user votes / item popularity are zeroed (test has fewer and older ones).
    thin_history: each feed loses a random share in [0, thin_history] of its history events.
    """
    batch = dict(batch)
    mask = batch["mask"]
    feeds = len(mask)
    if thin_candidates:
        keep = thin_candidates + (1 - thin_candidates) * torch.rand(feeds, 1, device=mask.device)
        batch["mask"] = mask & ((batch["target"] > 0) | (torch.rand(mask.shape, device=mask.device) < keep))
        batch["target"] = batch["target"] * batch["mask"]
    for name, share in (("collab", hide_votes), ("stats", hide_stats)):
        if share and name in batch:
            shown = torch.rand(feeds, 1, 1, device=mask.device) >= share
            batch[name] = batch[name] * shown.to(batch[name].dtype)
    if thin_history:
        length = batch["history_length"]
        events = batch["history_type"].shape[1]
        position = torch.arange(events, device=mask.device)[None, :]
        valid = position < length[:, None]
        drop = thin_history * torch.rand(feeds, 1, device=mask.device)
        keep = valid & (torch.rand(valid.shape, device=mask.device) >= drop)
        # Kept events first, in their order (0 = newest): stable sort on "dropped".
        order = torch.sort((~keep).to(torch.int8), dim=1, stable=True).indices
        for name in HISTORY_FIELDS:
            if name in batch:
                value = batch[name]
                index = order if value.dim() == 2 else order[..., None].expand(-1, -1, value.shape[-1])
                batch[name] = torch.gather(value, 1, index)
        batch["history_length"] = keep.sum(-1).to(length.dtype)
    return batch


def shift_history(batch: dict, keep: torch.Tensor) -> dict:
    """Keep only the history events where `keep` is True, kept ones first in their order (0 = newest)."""
    order = torch.sort((~keep).to(torch.int8), dim=1, stable=True).indices
    for name in HISTORY_FIELDS:
        if name in batch:
            value = batch[name]
            index = order if value.dim() == 2 else order[..., None].expand(-1, -1, value.shape[-1])
            batch[name] = torch.gather(value, 1, index)
    batch["history_length"] = keep.sum(-1).to(batch["history_length"].dtype)
    return batch


def augment_more(batch: dict, split_feeds: bool, history_shift: float, f_warp: float, vector_noise: float, block_drop: float, drop_event_kind: float, event_drop: float = 0.0, history_crop: float = 0.0) -> dict:
    """Plan AU (training only). split_feeds (AU1): a feed of 10+ candidates becomes two feeds, a random half of its
    candidates each (clicks stay where they fall); rows are packed to the width of the larger half, so memory stays.
    history_shift (AU2): this share of feeds loses its 1-10 newest events. f_warp (AU4): this share of feeds gets a
    random monotone transform of every f (power 0.5-2, level +-0.1): the order inside the feed stays, the level moves.
    vector_noise (AU5): gaussian noise of this relative size on item, event and user vectors. block_drop (AU6): each
    candidate loses one input block (f1-f3, f4-f5, votes, popularity, FF4) with this probability. drop_event_kind (AU7):
    this share of feeds loses all feed-click events (type 1, source 1) or all other events of its history."""
    batch = dict(batch)
    mask = batch["mask"]
    feeds, width = mask.shape
    device = mask.device
    if history_shift or drop_event_kind or event_drop or history_crop:
        length = batch["history_length"]
        events = batch["history_type"].shape[1]
        position = torch.arange(events, device=device)[None, :]
        keep = position < length[:, None]
        if history_shift:
            shift = torch.randint(1, 11, (feeds, 1), device=device) * (torch.rand(feeds, 1, device=device) < history_shift)
            keep = keep & (position >= shift) & (position < length[:, None])
            keep = keep | ((keep.sum(-1, keepdim=True) == 0) & (position < length[:, None]))  # never empty a history
        if drop_event_kind:
            chosen = torch.rand(feeds, 1, device=device) < drop_event_kind
            clicks = (batch["history_type"] == 1) & (batch["history_source"] == 1)
            kind = torch.rand(feeds, 1, device=device) < 0.5
            gone = chosen & torch.where(kind, clicks, ~clicks)
            kept = keep & ~gone
            keep = torch.where(kept.sum(-1, keepdim=True) > 0, kept, keep)
        if history_crop:  # AU13: this share of feeds keeps only a random number of its newest events
            cut = (torch.rand(feeds, 1, device=device) * length[:, None].float()).long() + 1
            chosen = torch.rand(feeds, 1, device=device) < history_crop
            keep = keep & (~chosen | (position < cut))
        if event_drop:  # AU13: every event drops out with this probability, at any place
            kept = keep & (torch.rand(feeds, events, device=device) >= event_drop)
            keep = torch.where(kept.sum(-1, keepdim=True) > 0, kept, keep)
        batch = shift_history(batch, keep)
    if f_warp:
        chosen = (torch.rand(feeds, 1, 1, device=device) < f_warp)
        power = torch.exp((torch.rand(feeds, 1, batch["floats"].shape[-1], device=device) * 2 - 1) * math.log(2))
        level = (torch.rand(feeds, 1, batch["floats"].shape[-1], device=device) * 2 - 1) * 0.1
        warped = (batch["floats"].float().clamp_min(0) ** power + level).clamp(0, 1).to(batch["floats"].dtype)
        batch["floats"] = torch.where(chosen, warped, batch["floats"])
    if vector_noise:
        for name in ("item", "history_item"):
            value = batch[name].float()
            scale = value.norm(dim=-1, keepdim=True) / math.sqrt(value.shape[-1])
            batch[name] = value + vector_noise * scale * torch.randn_like(value)
        user = batch["user"].float()
        batch["user"] = user + vector_noise * user.norm(dim=-1, keepdim=True) / math.sqrt(user.shape[-1]) * torch.randn_like(user)
    if block_drop:
        which = torch.randint(0, 5, (feeds, width), device=device)
        hit = torch.rand(feeds, width, device=device) < block_drop
        floats = batch["floats"].clone()
        floats[..., :3] = floats[..., :3].masked_fill((hit & (which == 0))[..., None], 0)
        floats[..., 3:] = floats[..., 3:].masked_fill((hit & (which == 1))[..., None], 0)
        batch["floats"] = floats
        for code, name in ((2, "collab"), (3, "stats"), (4, "future")):
            if name in batch:
                batch[name] = batch[name].masked_fill((hit & (which == code))[..., None], 0)
    if CANDIDATE_DROP:  # AU16: every candidate drops out with this probability; a feed whose clicks all dropped keeps one of them
        drop = (torch.rand(feeds, width, device=device) < CANDIDATE_DROP) & mask
        clicked = (batch["target"] > 0) & mask
        lost = clicked.any(-1) & ~(clicked & ~drop).any(-1)
        pick = torch.rand(feeds, width, device=device).masked_fill(~clicked, -1.0).argmax(-1)
        drop[lost, pick[lost]] = False
        keep = mask & ~drop
        keep = torch.where(keep.any(-1, keepdim=True), keep, mask)
        batch["mask"] = keep
        batch["target"] = batch["target"] * keep
        mask = keep
    if split_feeds:
        sizes = mask.sum(-1)
        if SPLIT_EXACT:  # AU1g: floor(n/2) random candidates go to the second half, so neither half exceeds ceil(width/2)
            draw = torch.rand(feeds, width, device=device).masked_fill(~mask, 2.0)
            rank = draw.argsort(1).argsort(1)
            half = (rank < (sizes // 2)[:, None]) & mask
        else:
            half = (torch.rand(feeds, width, device=device) < SPLIT_SHARE) & mask
        long = sizes >= SPLIT_MIN
        first = mask & (~half | ~long[:, None])   # short feeds stay whole in the first row
        second = mask & half & long[:, None]
        packed = split_width(width) if SPLIT_EXACT else int(torch.maximum(first.sum(-1), second.sum(-1)).max())
        orders = [torch.sort((~part).to(torch.int8), dim=1, stable=True).indices[:, :packed] for part in (first, second)]
        result = {}
        for name, value in batch.items():
            if name in CANDIDATE_FIELDS + ("cluster", "future_extra", "rows", "summary", "later_pos", "teacher") and torch.is_tensor(value):  # by name: a per-feed tensor may have width columns by chance
                parts = [torch.gather(value, 1, order if value.dim() == 2 else order[..., None].expand(-1, -1, *value.shape[2:])) for order in orders]
                result[name] = torch.cat(parts)
            elif torch.is_tensor(value) and value.dim() >= 1 and value.shape[0] == feeds:
                result[name] = torch.cat([value, value])
            else:
                result[name] = value
        result["mask"] = torch.cat([torch.gather(first, 1, orders[0]), torch.gather(second, 1, orders[1])])
        result["target"] = result["target"] * result["mask"]
        if SPLIT_FULL_WIDTH and "width" not in batch:  # AU1w (23.11): the halves keep the width input of the whole batch
            # (the network reads log1p(batch width) as a context input). Without it no training feed is wider than ~150,
            # while 57% of the val / test candidates sit in feeds of 150-300 candidates.
            result["width"] = torch.full((2 * feeds,), width, dtype=torch.float32, device=device)
        batch = result
    return batch


def split_width(width: int) -> int:
    """AU1g: the packed width of the halves of a batch of this width (short feeds of up to 9 stay whole)."""
    return min(width, max((width + 1) // 2, 9))


def near_duplicate_targets(batch: dict, weight: float) -> torch.Tensor:
    """AU8: a non-clicked candidate nearly identical to a clicked one of the feed (cosine > 0.95, same category) is a soft positive."""
    vectors = F.normalize(batch["item"].float(), dim=-1)
    near = (vectors @ vectors.transpose(1, 2) > 0.95) & (batch["category"][:, :, None] == batch["category"][:, None, :])
    clicked = (batch["target"] > 0) & batch["mask"]
    twin = (near & clicked[:, None, :]).any(-1) & batch["mask"] & ~clicked
    return batch["target"] + weight * twin.to(batch["target"].dtype)


HISTORY_FIELDS = ("history_item", "history_category", "history_type", "history_source", "history_slot", "history_index", "history_cluster", "history_stats", "history_f")


def future_batch(batch: dict, share: float) -> dict:
    """N3: the feed with its whole history, the candidates' f1..f5, popularity and votes hidden, and the events that came
    after the feed (from the history of the user's next feed) appended as positives. Feeds without them weigh 0."""
    rows = len(batch["mask"])
    chosen = torch.randperm(rows, device=batch["mask"].device)[: max(1, round(rows * share))]
    skip = ("rows", "pos", "summary", "shift", "slot", "later_pos", "future_item", "future_category", "future_valid")
    pick = {name: value[chosen] for name, value in batch.items() if name not in skip}
    if "target" not in pick:
        pick["target"] = torch.zeros(pick["mask"].shape, device=pick["mask"].device)
    items, real = batch["future_item"][chosen], batch["future_valid"][chosen]
    duplicate = torch.zeros_like(pick["mask"])
    for slot in range(items.shape[1]):
        duplicate = duplicate | ((pick["item"] == items[:, None, slot, :]).all(-1) & real[:, slot, None])
    pick["mask"] = torch.cat([pick["mask"] & ~duplicate, real], dim=1)
    pick["target"] = torch.cat([torch.zeros_like(pick["target"]), real.to(pick["target"].dtype)], dim=1)
    pick["item"] = torch.cat([pick["item"], items.to(pick["item"].dtype)], dim=1)
    pick["category"] = torch.cat([pick["category"], batch["future_category"][chosen]], dim=1)
    if "cluster" in pick:
        pick["cluster"] = torch.cat([pick["cluster"], torch.zeros_like(pick["cluster"][:, : items.shape[1]])], dim=1)
    for name in ("floats", "stats", "collab", "future"):
        if name in pick:
            zero = torch.zeros_like(pick[name])
            pick[name] = torch.cat([zero, zero[:, :1].expand(-1, items.shape[1], *zero.shape[2:])], dim=1)
    pick["hidden"] = torch.ones_like(pick["mask"][:, :1])
    pick["weight"] = real.any(-1).float() + 1e-6
    return pick


def next_batch(batch: dict, share: float, window: int = 10, signature: str = "feed", positives: int = 1, wide: int = 0) -> dict | None:
    """Next-event task (plan block 2): history events are clicks of earlier feeds too, and there are 100 times more of them.

    In a share of the feeds that have one, the newest event with the feed-click signature (type 1, source 1: DG4) among the
    `window` newest is cut out of the history together with everything newer, and becomes the one positive among the real
    candidates of the feed. f1..f5, popularity and votes are unknown for it, so they are zeroed for every candidate
    (the model gets `hidden_flag`); the similarity features are recomputed against the shortened history in the model.
    Candidates that are the same item as the positive are masked out.

    signature: "feed" = type 1 from source 1; "source" = any type from source 1 (17% of feed clicks show up as another type).
    positives: the K newest signed events are cut out and all are positives (everything newer than the oldest of them goes too).
    """
    length = batch["history_length"]
    events = batch["history_type"].shape[1]
    position = torch.arange(events, device=length.device)[None, :]
    has_vector = ~(batch["history_item"] == 0).all(-1)
    signed = (batch["history_source"] == 1) & has_vector & (position < window) & (position < length[:, None] - 1)
    if signature == "feed":
        signed = signed & (batch["history_type"] == 1)
    # A fixed random share of the rows (its size is known on the host: no sync); rows without a signed event get weight 0.
    chosen = torch.randperm(len(length), device=length.device)[: max(1, round(len(length) * share))]
    signed = signed[chosen]
    order = signed.cumsum(-1)
    found = signed.any(-1)
    pick = {name: value[chosen] for name, value in batch.items() if name not in ("rows", "pos", "summary", "shift", "slot")}
    if "target" not in pick:  # test feeds
        pick["target"] = torch.zeros(pick["mask"].shape, device=length.device)
    pick.pop("later_pos", None)
    row = torch.arange(len(chosen), device=length.device)
    if wide:
        # N2: `wide` more negatives per feed, candidates of other feeds of the batch: closer to the unselected candidate set
        # of val and test. Their pair features are unknown, but this pass hides those for everyone anyway.
        sizes = pick["mask"].sum(-1)
        source = (row[:, None] + torch.randint(1, max(len(row), 2), (len(row), wide), device=length.device)) % len(row)
        place = (torch.rand(len(row), wide, device=length.device) * sizes[source]).long()  # real candidates come first in a row
        pick["mask"] = torch.cat([pick["mask"], (sizes[source] > 0) & (source != row[:, None])], dim=1)
        pick["target"] = torch.cat([pick["target"], pick["target"].new_zeros(len(row), wide)], dim=1)
        for name in ("item", "category", "cluster"):
            if name in pick:
                pick[name] = torch.cat([pick[name], pick[name][source, place]], dim=1)
        for name in ("floats", "stats", "collab", "future"):
            if name in pick:
                pick[name] = torch.cat([pick[name], pick[name].new_zeros(len(row), wide, pick[name].shape[-1])], dim=1)
    chosen_events, valid, items, categories, event_clusters = [], [], [], [], []
    for number in range(1, positives + 1):  # index 0 = newest event
        this = signed & (order == number)
        place = this.to(torch.int8).argmax(-1)
        item = pick["history_item"][row, place]
        real = this.any(-1)
        for earlier in items:  # the same item again is not a second positive
            real = real & ~(item == earlier).all(-1)
        chosen_events.append(torch.where(this.any(-1), place, torch.zeros_like(place)))
        valid.append(real)
        items.append(item)
        categories.append(pick["history_category"][row, place])
        if "history_cluster" in pick:
            event_clusters.append(pick["history_cluster"][row, place])
    newest = torch.stack(chosen_events, dim=-1).amax(-1)  # the oldest of the cut events
    index = (position + newest[:, None] + 1).clamp_max(events - 1)
    for name in HISTORY_FIELDS:
        if name in pick:
            value = pick[name]
            pick[name] = torch.gather(value, 1, index if value.dim() == 2 else index[..., None].expand(-1, -1, value.shape[-1]))
    pick["history_length"] = pick["history_length"] - newest - 1
    duplicate = torch.zeros_like(pick["mask"])
    for item, real in zip(items, valid):
        duplicate = duplicate | ((pick["item"] == item[:, None, :]).all(-1) & real[:, None])
    one = torch.ones_like(pick["mask"][:, :1])
    real = torch.stack(valid, dim=-1)
    pick["mask"] = torch.cat([pick["mask"] & ~duplicate, real], dim=1)
    pick["target"] = torch.cat([torch.zeros_like(pick["target"]), real.to(pick["target"].dtype)], dim=1)
    pick["item"] = torch.cat([pick["item"], torch.stack(items, dim=1)], dim=1)
    pick["category"] = torch.cat([pick["category"], torch.stack(categories, dim=1)], dim=1)
    if event_clusters:
        pick["cluster"] = torch.cat([pick["cluster"], torch.stack(event_clusters, dim=1)], dim=1)
    for name in ("floats", "stats", "collab", "future"):
        if name in pick:
            zero = torch.zeros_like(pick[name])
            pick[name] = torch.cat([zero, zero[:, :positives]], dim=1)
    pick["hidden"] = one
    pick["weight"] = found.float() + 1e-6  # feeds without a positive add 0 to the loss
    return pick


RANKING_LOSSES = ("approx", "lambdarank", "ranknet", "any")


def ranking_loss(kind: str, logits, mask, target, temperature: float = 1.0, standardize: bool = False):
    """Losses aimed at NDCG, all per feed and averaged over feeds.

    any:        softmax where the numerator is the sum over all clicks ("one of the clicks is on top").
    approx:     ApproxNDCG - the rank of a click is a sum of sigmoids of score differences, the loss is 1 - smooth NDCG.
    ranknet:    logistic loss on every (clicked, not clicked) pair.
    lambdarank: the same pairs weighted by the change of NDCG if the two swapped places at their current ranks.
    """
    positive = (target > 0) & mask
    if kind == "any":
        masked = logits.masked_fill(~mask, float("-inf"))
        return (torch.logsumexp(masked, -1) - torch.logsumexp(masked.masked_fill(~positive, float("-inf")), -1)).mean()
    difference = logits[:, :, None] - logits[:, None, :]  # score of i minus score of j
    if kind == "approx":
        if standardize:
            # Scores standardized inside the feed: otherwise the network spreads them until every sigmoid saturates and the
            # gradient vanishes (LS2: within-feed spread 166 against 1 for softmax), and the temperature means nothing.
            count = mask.sum(-1, keepdim=True).clamp_min(1)
            mean = (logits * mask).sum(-1, keepdim=True) / count
            spread = ((((logits - mean) * mask) ** 2).sum(-1, keepdim=True) / count).sqrt().clamp_min(1e-3)
            difference = ((logits - mean) / spread)[:, :, None] - ((logits - mean) / spread)[:, None, :]
        rank = 0.5 + (torch.sigmoid(-difference / temperature) * mask[:, None, :]).sum(-1)  # 1 + others above; the own term gives 0.5
        gain = (positive / torch.log2(1 + rank)).sum(-1)
        ideal = torch.cumsum(1 / torch.log2(torch.arange(logits.shape[1], device=logits.device) + 2.0), 0)
        count = positive.sum(-1)
        return (1 - gain / ideal[(count - 1).clamp_min(0)]).mean()
    pair = positive[:, :, None] & (mask & ~positive)[:, None, :]  # i clicked, j not
    weight = pair.float()
    if kind == "lambdarank":
        with torch.no_grad():
            rank = 1 + ((difference < 0) & mask[:, None, :]).sum(-1)
            discount = 1 / torch.log2(1.0 + rank)
            weight = weight * (discount[:, :, None] - discount[:, None, :]).abs()
    cost = F.softplus(-difference)
    return ((cost * weight).sum((1, 2)) / weight.sum((1, 2)).clamp_min(1e-6)).mean()


def embedding_loss(logits, batch, feed_weight=None):
    """EM1 (user's idea): ||sum_i p_i e_i - t||^2 per feed, p = softmax of the scores over the feed's candidates, e_i the
    normalized vectors of the candidates, t the normalized mean vector of the positives. Probability on a candidate similar to
    the chosen one costs less than on a different one. Feeds without a positive get weight 0."""
    mask, target = batch["mask"], batch["target"].float() * batch["mask"]
    vectors = F.normalize(batch["item"].float(), dim=-1)
    probability = torch.softmax(logits.float().masked_fill(~mask, float("-inf")), dim=-1)
    expected = torch.einsum("bn,bnd->bd", probability, vectors)
    chosen = F.normalize(torch.einsum("bn,bnd->bd", target, vectors), dim=-1)
    per_feed = (expected - chosen).square().sum(-1)
    weight = (target.sum(-1) > 0).float() * (1.0 if feed_weight is None else feed_weight.float())
    return (per_feed * weight).sum() / weight.sum().clamp_min(1e-6)


def asym_position_loss(logits, batch, positive_weight, negative_log_weight, feed_weight=None):
    """AP1 (user's idea, 20.11): production order makes zeros and ones asymmetric. A non-clicked candidate deep in the feed
    may never have been seen: it enters the softmax denominator with the weight e(place) (the examination curve, click
    rate of the place over that of the top). A click deep in the feed is a strong one: weight 1 / e(place), capped. The
    weights are tables over the place (0..300), so the step stays graph-friendly. Train feeds only (they have `pos`)."""
    mask, target = batch["mask"], batch["target"]
    logits = logits.float()
    place = batch["pos"].long().clamp(0, len(positive_weight) - 1)
    positive = (target > 0) & mask
    adjusted = (logits + torch.where(positive, torch.zeros_like(logits), negative_log_weight[place])).masked_fill(~mask, float("-inf"))
    log_probability = (logits - torch.logsumexp(adjusted, dim=-1, keepdim=True)).masked_fill(~mask, 0)
    weight = target.float() * positive_weight[place] * mask
    per_feed = -(log_probability * weight).sum(-1) / weight.sum(-1).clamp_min(1e-6)
    if feed_weight is not None:
        return (per_feed * feed_weight).sum() / feed_weight.sum().clamp_min(1e-6)
    return per_feed.mean()


def deep_ndcg_loss(logits, batch, start: int = 5, temperature: float = 0.3, feed_weight=None):
    """LSD (20.11): ApproxNDCG (scores standardized in the feed) only on the feeds whose best click is now below place
    `start` (rank from the current scores, no gradient). NDCG losses help deep clicks (+0.006..0.012 against a seed control)
    but break the top (-0.09 / -0.25 where softmax already had the click first), so the top is left to softmax. The sum
    over the selected feeds is divided by all feeds: the weight is per feed of the batch."""
    mask, target = batch["mask"], batch["target"]
    logits = logits.float()
    positive = (target > 0) & mask
    with torch.no_grad():
        masked = logits.masked_fill(~mask, float("-inf"))
        best = masked.masked_fill(~positive, float("-inf")).amax(-1, keepdim=True)
        place = ((masked > best) & mask).sum(-1)  # candidates above the best click
        deep = (place >= start) & positive.any(-1)
    count = mask.sum(-1, keepdim=True).clamp_min(1)
    mean = (logits * mask).sum(-1, keepdim=True) / count
    spread = ((((logits - mean) * mask) ** 2).sum(-1, keepdim=True) / count).clamp_min(1e-6).sqrt()  # clamp before the root: sqrt'(0) = inf, and inf * 0 = NaN on the empty dummy feeds of a graph batch
    z = ((logits - mean) / spread).masked_fill(~mask, 0)
    rank = 0.5 + (torch.sigmoid(-(z[:, :, None] - z[:, None, :]) / temperature) * mask[:, None, :]).sum(-1)
    gain = (positive / torch.log2(1 + rank)).sum(-1)
    ideal = torch.cumsum(1 / torch.log2(torch.arange(logits.shape[1], device=logits.device) + 2.0), 0)
    per_feed = (1 - gain / ideal[(positive.sum(-1) - 1).clamp_min(0)]) * deep
    if feed_weight is not None:
        return (per_feed * feed_weight).sum() / feed_weight.sum().clamp_min(1e-6)
    return per_feed.mean()


def adjacent_pair_loss(logits, batch, span: int = 2, feed_weight=None):
    """AG91 (23.11): pairwise logistic loss of every click against the non-clicked candidates production showed within
    `span` places of it. Those were surely seen next to the click, so their zero is a reliable negative (deep zeros may
    be unseen). A feed without such pairs gives 0. Train feeds only (they have `pos`); fixed shapes, graph-friendly."""
    mask, target = batch["mask"], batch["target"]
    logits = logits.float()
    place = batch["pos"].long()
    known = mask & (place >= 0)
    positive = (target > 0) & known
    negative = (target <= 0) & known
    near = (place[:, :, None] - place[:, None, :]).abs() <= span
    pairs = (positive[:, :, None] & negative[:, None, :] & near).float()
    per_pair = F.softplus(-(logits[:, :, None] - logits[:, None, :]))
    per_feed = (per_pair * pairs).sum((-1, -2)) / pairs.sum((-1, -2)).clamp_min(1.0)
    if feed_weight is not None:
        return (per_feed * feed_weight).sum() / feed_weight.sum().clamp_min(1e-6)
    return per_feed.mean()


def teacher_loss(logits, batch, temperature: float = 1.0, feed_weight=None):
    """KD1: cross-entropy of the feed's softmax toward the softmax of the teacher's logits (temperature t), on the feeds
    with a click, like the main loss (which gives 0 to a feed without one)."""
    mask = batch["mask"]
    logits = logits.float()
    wanted = torch.softmax((batch["teacher"].float() / temperature).masked_fill(~mask, float("-inf")), dim=-1).masked_fill(~mask, 0)
    log_probability = F.log_softmax(logits.masked_fill(~mask, float("-inf")), dim=-1).masked_fill(~mask, 0)
    clicked = ((batch["target"] > 0) & mask).any(-1).float()
    per_feed = -(wanted * log_probability).sum(-1) * clicked
    if feed_weight is not None:  # normalised like the main loss: over all feeds of the batch
        return (per_feed * feed_weight).sum() / feed_weight.sum().clamp_min(1e-6)
    return per_feed.mean()


def within_category_loss(logits, batch, feed_weight=None):
    """A3: listwise softmax of every click among the candidates of its own category only (AGD1: the network loses most
    inside a category). A click alone in its category gives 0. The diagonal is always kept, so no row is all -inf."""
    mask, target = batch["mask"], batch["target"].float()
    logits = logits.float()
    category = batch["category"]
    same = ((category[:, :, None] == category[:, None, :]) & mask[:, None, :]) | torch.eye(logits.shape[1], dtype=torch.bool, device=logits.device)[None]
    log_probability = (logits - torch.logsumexp(logits[:, None, :].masked_fill(~same, float("-inf")), dim=-1)).masked_fill(~mask, 0)
    weight = target * mask
    per_feed = -(log_probability * weight).sum(-1) / weight.sum(-1).clamp_min(1e-6)
    if feed_weight is not None:
        return (per_feed * feed_weight).sum() / feed_weight.sum().clamp_min(1e-6)
    return per_feed.mean()


def loss_function(kind: str, logits, batch, click_weight=None, below_click_weight=None, shift_weight="", temperature: float = 1.0, approx_weight: float = 0.0, feed_weight=None, smoothing: float = 0.0):
    """Listwise softmax over the feed (every click is a correct answer) or pointwise BCE.

    click_weight: tensor indexed by position, the weight of a click there (inverse propensity).
    below_click_weight: candidates below the last click of the feed stay negatives, but this much weaker.
    shift_weight: "candidates" or "feeds" - importance weights p(val)/p(train) from shift_weights.py (batch["shift"]: candidate, feed).
    """
    mask, target = batch["mask"], batch["target"]
    logits = logits.float()
    if kind == "bce":
        return F.binary_cross_entropy_with_logits(logits[mask], target[mask])
    if kind == "approx" and temperature != 1.0:
        return ranking_loss(kind, logits, mask, target, temperature, standardize=True)
    if kind in RANKING_LOSSES:
        return ranking_loss(kind, logits, mask, target)
    if below_click_weight is not None:
        last_click = (batch["pos"] * target.long()).amax(-1, keepdim=True)
        logits = logits + math.log(below_click_weight) * (batch["pos"] > last_click)
    if shift_weight == "candidates":
        logits = logits + batch["shift"][..., 0].float().clamp_min(1e-3).log()  # weighted softmax: sum of w * exp(score)
    log_probability = F.log_softmax(logits.masked_fill(~mask, float("-inf")), dim=-1).masked_fill(~mask, 0)
    weight = target if click_weight is None else target * click_weight[batch["pos"].clamp(0, len(click_weight) - 1)]
    if shift_weight == "candidates":
        weight = weight * batch["shift"][..., 0].float()
    per_feed = -(log_probability * weight).sum(-1) / weight.sum(-1).clamp_min(1e-6)
    if smoothing:
        per_feed = (1 - smoothing) * per_feed - smoothing * log_probability.sum(-1) / mask.sum(-1).clamp_min(1)
    if shift_weight == "feeds":
        feed_weight = batch["shift"][:, 0, 1].float()
        return (per_feed * feed_weight).sum() / feed_weight.sum()
    if kind == "lambda":
        # NDCG discount of the best-ranked click of the feed as the feed weight: an error near the top costs the metric
        # more than one deep in the feed, and plain softmax does not know it.
        with torch.no_grad():
            masked = logits.masked_fill(~mask, float("-inf"))
            best = masked.masked_fill(target == 0, float("-inf")).amax(-1, keepdim=True)
            rank = ((masked > best) & mask).sum(-1).float() + 1
            feed_weight = 1 / torch.log2(1 + rank)
        return (per_feed * feed_weight).sum() / feed_weight.sum()
    if approx_weight:  # plain softmax plus smooth NDCG on standardized scores
        return per_feed.mean() + approx_weight * ranking_loss("approx", logits, mask, target, temperature, standardize=True)
    if kind == "mix":  # plain softmax plus the NDCG-weighted pairs
        return per_feed.mean() + 0.5 * ranking_loss("lambdarank", logits, mask, target)
    if feed_weight is not None:  # clamp: a small batch (SP15 step boundaries) may have no feed of the next-event task, 0 / 0
        return (per_feed * feed_weight).sum() / feed_weight.sum().clamp_min(1e-6)
    return per_feed.mean()


class GpuMeter:
    """Samples GPU utilization, memory and power every 5 s; the first 30 s (warm-up) are dropped."""

    def __init__(self):
        self.samples, self.started = [], time.time()
        command = ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,power.draw", "--format=csv,noheader,nounits", "-l", "5"]
        self.process = subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
        threading.Thread(target=self.read, daemon=True).start()

    def read(self):
        for line in self.process.stdout:
            values = line.replace(" ", "").split(",")
            if time.time() - self.started > 30 and len(values) == 3:
                try:
                    self.samples.append([float(value) for value in values])
                except ValueError:  # nvidia-smi sometimes prints a message instead of numbers ("GPU access blocked by the operating system")
                    self.blocked = getattr(self, "blocked", 0) + 1

    def stop(self) -> dict:
        self.process.terminate()
        load, memory, power = np.array(self.samples or [[0, 0, 0]]).T
        return {"gpu_utilization_mean": float(load.mean()), "gpu_utilization_median": float(np.median(load)), "gpu_samples": len(load),
                "gpu_memory_max_mib": float(memory.max()), "gpu_power_mean_w": float(power.mean())}


@torch.inference_mode()
def predict(model, split: Split, tokens: int) -> np.ndarray:
    model.eval()
    scores = torch.zeros(len(split.item_id), device="cuda")
    for batch in split.stream(split.batches(np.arange(len(split.sizes)), tokens, 1024, shuffle=False)):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(batch)
        scores[batch["rows"][batch["mask"]]] = logits.float()[batch["mask"]]
    return scores.double().cpu().numpy()


@click.command()
@click.option("--name", required=True)
@click.option("--size", type=click.Choice(list(features.SIZES)), default="S")
@click.option("--mode", type=click.Choice(list(validation.TRAIN_CUTOFFS)), default="full")
@click.option("--seed", default=1)
@click.option("--order-seed", default=None, type=int, help="Seed of the batch order; default: --seed.")
@click.option("--epochs", default=4)
@click.option("--learning-rate", default=1e-3)
@click.option("--weight-decay", default=0.01)
@click.option("--width", default=128)
@click.option("--layers", default=3)
@click.option("--dropout", default=0.1)
@click.option("--loss", type=click.Choice(["list", "bce", "lambda", "mix", *RANKING_LOSSES]), default="list")
@click.option("--loss-temperature", default=1.0, help="Temperature of ApproxNDCG on within-feed standardized scores (1.0 with --loss approx = the old unstandardized version).")
@click.option("--approx-weight", default=0.0, help="ApproxNDCG on standardized scores added to the softmax loss with this weight.")
@click.option("--tokens", default=48000, help="Padded candidates per batch.")
@click.option("--max-feeds", default=512, help="Feeds per batch at most.")
@click.option("--no-history", is_flag=True, help="Ablation: hide the history from the model.")
@click.option("--norm-inputs", is_flag=True, help="LayerNorm on history and candidate tokens, small embedding init.")
@click.option("--history-layers", default=0, help="Self-attention layers over the history before candidates attend to it.")
@click.option("--attention-bias", is_flag=True, help="Cosine and same-category as a learned bias of the attention to history.")
@click.option("--pair-extra", is_flag=True, help="With --attention-bias: six more candidate-event pair features (cosine to type-1, to type-1 source-1 and to recent events, thresholds, recent same category).")
@click.option("--pair-learned", is_flag=True, help="With --attention-bias: cosine after a learned 128->32 projection as a pair feature.")
@click.option("--self-bias", is_flag=True, help="Candidate-candidate cosine and same category as a learned bias of the self-attention.")
@click.option("--no-self", is_flag=True, help="Ablation: candidates of a feed do not attend to each other.")
@click.option("--split-feeds", is_flag=True, help="AU1: every train feed of 10+ candidates becomes two feeds of random halves.")
@click.option("--split-share", default=0.5, help="AU18: with --split-feeds, each candidate goes to the second part with this chance.")
@click.option("--split-min", default=10, help="AU17: with --split-feeds, feeds of at least this many candidates are split.")
@click.option("--candidate-drop", default=0.0, help="AU16: each train candidate drops out with this probability, a feed keeps at least one click.")
@click.option("--split-exact", is_flag=True, help="AU1g: with --split-feeds, halves of exactly n/2 packed to a fixed width, so it runs with --graphs.")
@click.option("--history-shift", default=0.0, help="AU2: share of train feeds that lose their 1-10 newest history events.")
@click.option("--f-warp", default=0.0, help="AU4: share of train feeds with a random monotone transform of every f.")
@click.option("--vector-noise", default=0.0, help="AU5: relative size of gaussian noise on item, event and user vectors.")
@click.option("--block-drop", default=0.0, help="AU6: probability that a train candidate loses one input block.")
@click.option("--drop-event-kind", default=0.0, help="AU7: share of train feeds that lose all feed-click events or all other events.")
@click.option("--near-duplicates", default=0.0, help="AU8: soft positive weight of near-duplicates of a clicked candidate.")
@click.option("--thin-candidates", default=0.0, help="Each train feed keeps a random share in [x, 1] of its non-clicked candidates per step; 0 = off.")
@click.option("--hide-votes", default=0.0, help="Share of train feeds with the similar-user votes zeroed per step.")
@click.option("--hide-stats", default=0.0, help="Share of train feeds with the item popularity zeroed per step.")
@click.option("--thin-history", default=0.0, help="Each train feed loses a random share in [0, x] of its history events per step.")
@click.option("--recent-days", default=0, help="The last N days of the training window weigh twice in the loss; 0 = off.")
@click.option("--next-weight", default=0.0, help="Next-event task (next_batch) as an auxiliary loss with this weight.")
@click.option("--next-share", default=0.5, help="Share of the feeds that also give a next-event example per step.")
@click.option("--next-pretrain", default=0, help="Epochs of the next-event task alone before the click training.")
@click.option("--next-signature", type=click.Choice(["feed", "source"]), default="feed", help="Positive of the next-event task: type 1 from source 1, or any type from source 1.")
@click.option("--next-positives", default=1, help="Number of newest signed events cut out as positives.")
@click.option("--next-unlabeled", default="", help="Feeds without labels that also feed the next-event task: comma list of holdout (stale mode: train days from 15.09), val, test.")
@click.option("--next-unlabeled-weight", default=1.0, help="Weight of an unlabeled feed against a train feed in the next-event task.")
@click.option("--val-fold", default=-1, help="Train on the val feeds of the other folds too (validation.fold_of); val NDCG is then on this fold only. -1 = off, 5 = all val (for test).")
@click.option("--pseudo", default="", help="N5: val predictions (parquet with feed_id, item_id, score) whose top candidates become labels of all val feeds.")
@click.option("--pseudo-top", default=1, help="N5: candidates per feed taken as positives.")
@click.option("--init-from", default="", help="Fast checks: start from this trained run; new inputs start at zero.")
@click.option("--val-train-fresh", is_flag=True, help="PB1: with --mode stale and --val-fold 0..4 the val training folds keep fresh (3-day) features, only the measured fold gets -stale (the lag mismatch of the submission).")
@click.option("--teacher", default="", help="KD1: train-M cache file of teacher logits (teacher.py mean); the target becomes (1 - w) x clicks + w x softmax(teacher).")
@click.option("--teacher-weight", default=0.5)
@click.option("--teacher-temperature", default=1.0)
@click.option("--attn-mass", is_flag=True, help="30.11 (DIN): log-sum-exp of the history attention logits per head into the candidate.")
@click.option("--pointwise-attn", is_flag=True, help="30.11 (HSTU): a parallel unnormalised SiLU history attention branch.")
@click.option("--field-se", is_flag=True, help="30.11 (FiBiNET): squeeze-excitation weights of the candidate's PLE input fields.")
@click.option("--aux-skip-random", is_flag=True, help="AUXR1: the production-order head (--aux-position --aux-listwise) skips train feeds above --random-threshold in --random-feeds (RP4 posterior).")
@click.option("--diff-attn", is_flag=True, help="DA1: differential attention in the candidate -> history attention (two softmax maps on the halves of each head, the second without the pair bias).")
@click.option("--causal-layers", default=0, help="DNX1: causal transformer layers over the history events (an event sees itself and older events).")
@click.option("--dense-next", default=0.0, help="DNX1: weight of the dense next-event loss on the causal history states (needs --causal-layers).")
@click.option("--tail-bank", default=0, help="AR10: candidates attend only to the user token and this many newest events; older ones are pooled.")
@click.option("--tail-tokens", default=16, help="AR10: learned queries that pool the older events.")
@click.option("--user-fraction", default=1.0, help="BG1 (30.11): train on the feeds of this hashed share of the people only (per seed, unknown users by feed); 1 = all.")
@click.option("--teacher-val-weight", default=0.0, help="TV1 (30.11): with --val-fold, the labeled val feeds also learn the teacher (val cache <teacher>.npy, teacher.py from-val): (1 - w) x clicks + w x softmax(teacher) on val; 0 = clicks only (as before).")
@click.option("--split-full-width", is_flag=True, help="AU1w: halves of --split-feeds keep the width input of the unsplit batch.")
@click.option("--split-val", is_flag=True, help="PB1: split the labeled val training feeds into random halves too (as --split-feeds does with train), so val feeds are not the only whole labeled feeds.")
@click.option("--val-weight", default=20.0, help="Weight of a labeled val feed against a train feed.")
@click.option("--self-learned", is_flag=True, help="PF6: the learned cosine (pair projection) as a candidate-pair feature too.")
@click.option("--pair-projections", default=1, help="PF7: number of learned 32-dimensional similarity spaces.")
@click.option("--heads", default=4)
@click.option("--ffn", default=4, help="Width of the block feed-forward layer, in model widths.")
@click.option("--smoothing", default=0.0, help="Label smoothing of the listwise softmax.")
@click.option("--warmup", default=0.05, help="Share of the steps with a rising learning rate.")
@click.option("--user-stats", is_flag=True, help="D1: history summary (length, variety, feed-click and strong shares) in the user token.")
@click.option("--pair-asym", is_flag=True, help="P1: a separate projection for history events in the learned pair measure (transitions, not similarity).")
@click.option("--pair-typed", is_flag=True, help="P2: the projected event is shifted by its type and source.")
@click.option("--pair-values", is_flag=True, help="AR1: the attention-weighted pair features of every head enter the output of the history attention.")
@click.option("--cross-scalars", is_flag=True, help="AR3: two DCN-v2 cross layers over the scalar candidate inputs.")
@click.option("--feed-history", is_flag=True, help="AR2: history events attend to the feed candidates before the blocks.")
@click.option("--pair-ple", is_flag=True, help="PL4: PLE codes of the history pair features, a learned curve per head.")
@click.option("--self-ple", is_flag=True, help="PL5: PLE codes of the candidate-candidate cosine in the self-attention bias.")
@click.option("--ple-by-type", is_flag=True, help="PL7: with --pair-ple, a PLE curve of the candidate-event cosine per event group (feed click / other type 1 / strong), on top of the shared one (zero at the start).")
@click.option("--pair-position", is_flag=True, help="AR5: the event's place (log) as a PLE-coded pair feature of the history attention.")
@click.option("--attention-gate", is_flag=True, help="AR6: output gate of the history attention, 1 + tanh(W token).")
@click.option("--category-film", is_flag=True, help="A1: the learned similarity projection scaled and shifted per category (zero start).")
@click.option("--kernel-pairs", is_flag=True, help="A2: a learned nonlinear kernel of candidate and event vectors as 2 more pair features of the history attention.")
@click.option("--user-mlp", is_flag=True, help="A5: residual MLP on the user token and a learned user-candidate cosine as a candidate scalar.")
@click.option("--feed-counts", is_flag=True, help="FC1: same-category and near-duplicate counts inside the feed as candidate scalars.")
@click.option("--asym-pos", default=0.0, help="AP1: a non-clicked candidate enters the softmax denominator with weight e(place)^this (0 = off).")
@click.option("--asym-cap", default=1.0, help="AP1: a click has weight 1 / e(place), capped at this (1 = off).")
@click.option("--deep-ndcg", default=0.0, help="LSD: weight of ApproxNDCG on the feeds whose best click is below place --deep-from.")
@click.option("--deep-from", default=5, help="LSD: the ApproxNDCG term only for feeds with at least this many candidates above the best click.")
@click.option("--adjacent-weight", default=0.0, help="AG91: weight of the pairwise loss of clicks against non-clicked candidates within --adjacent-span production places.")
@click.option("--adjacent-span", default=2, help="AG91: places around a click whose zeros are paired with it.")
@click.option("--within-weight", default=0.0, help="A3: weight of the listwise softmax among the candidates of the click's own category.")
@click.option("--self-diff", default=0, help="PL9: learned candidate scalars whose pairwise differences bias the candidate-candidate attention (0 = off).")
@click.option("--maxsim", default=0, help="AR7: number of learned max-sim projections added to the score (0 = off).")
@click.option("--smoke", default=0, help="Pre-flight check: one batch of every batch-width bucket (widest first, so every graph is captured), then this many timed steps and the val prediction; prints peak memory and step time, saves nothing.")
@click.option("--profile", is_flag=True, help="With --smoke: torch.profiler over the timed steps, top operations by GPU time (use without --graphs to see the operations).")
@click.option("--fast-pairs", is_flag=True, help="Speed: pair features of the history attention as [B, F, N, H] with H padded to a multiple of 8 (one matmul per block, no layout copies in SDPA).")
@click.option("--drop-path", default=0.0, help="AR13: stochastic depth, probability that a residual branch of a block is dropped for a feed in training.")
@click.option("--history-stats", is_flag=True, help="AR8: popularity of every history event's item (hstats.npy, 4 log1p counts) in the event token.")
@click.option("--future-gate", is_flag=True, help="AR12: FF4 columns scaled per feed by 1 + tanh(W [log history length, log feed width]); 1 at the start.")
@click.option("--qk-norm", is_flag=True, help="AR11: LayerNorm of queries and keys per head in the biased attention blocks.")
@click.option("--history-temper", is_flag=True, help="PL10: inverse temperature of the attention to the history per head, a learned PLE curve of log(history length); 1 at the start.")
@click.option("--history-buckets", default=0, help="SP15 speed: K steps of history length (K = 4: 64 / 128 / 192 / 256); batches keep one step and cut the history to it. 0 = off.")
@click.option("--volume-norm", is_flag=True, help="SC1: log counts shifted by the log of the train volume behind the feed's day (VOLUME_COLUMNS).")
@click.option("--length-weight", default=0.0, help="LN2: feed weights p_val(length) / p_train(shown) clipped to [1/x, x] (x = this value; 0 = off). Train length = shows (max pos + 1), as val lengths look like shows (LT1).")
@click.option("--pos-rank", is_flag=True, help="PT5: train pos is the rank inside the feed from the top (no holes of the filtered shows), for the position tower and the order heads.")
@click.option("--tower-cap", default=0, help="PT5: the position tower sees only the first K places (0 = all); the end of a feed is the logging stop point (LT1), not attention.")
@click.option("--lag-mix", default=0.0, help="AU11: this share of train feeds reads the -lag7 copies (collab.py COLLAB_LAG=7, item_stats.py ITEM_STATS_LAG=7) of the lagged inputs.")
@click.option("--event-drop", default=0.0, help="AU13: every train history event drops out with this probability.")
@click.option("--history-crop", default=0.0, help="AU13: this share of train feeds keeps only a random number of its newest events.")
@click.option("--min-day", default=0, help="SC2: train only on feeds from this day of the window on (0 = all days).")
@click.option("--oof-fold", default=-1, help="AG22n: train on the users outside fold F of 2 (user id hash; feed id for unknown users) and score the train feeds of fold F at the end; -1 = off.")
@click.option("--second-pass", is_flag=True, help="A7: a second candidate attention with the preliminary score differences, its head from zero.")
@click.option("--history-fill", default="", help="AG62n: restored vectors of history events without one (restore_vectors.py build), cache name prefix, e.g. pfz.")
@click.option("--host-table", is_flag=True, help="SP7: lazy cache loading and the train vector table in RAM, gathered by the batch threads (frees ~6.5 GB of the card on M).")
@click.option("--embed-next", default=0.0, help="EM1: weight of the embedding loss (expected vector of the predicted candidates vs the chosen one) in the next-event task, relative to its list loss.")
@click.option("--embed-main", default=0.0, help="EM1: the same loss on the main task (clicks), added to the main list loss with this weight.")
@click.option("--val-every", default=4, help="SP13: predict val every this many epochs (and always after the last); 1 = every epoch.")
@click.option("--graph-step", default=1.12, help="--graphs: ratio between neighbouring batch-width buckets; larger = fewer captured graphs and less reserved memory (same math).")
@click.option("--ple-bins", default=16, help="PL6: PLE bins per scalar.")
@click.option("--ple-dim", default=8, help="PL6: PLE embedding size per scalar.")
@click.option("--future-resample", default=0, help="FR1: K draws of the FF4 train reference (future_f5.py --seed k): epoch e uses draw (e - 1 + seed - 1) mod K.")
@click.option("--compact-table", is_flag=True, help="Memory: the train split keeps on the card only the item vectors it uses (same vectors, renumbered rows).")
@click.option("--graphs/--no-graphs", default=None, help="Speed: CUDA graphs of the training step, batches padded to size buckets. Default: on for --size L (with --host-table and --compact-table, so the graphs fit), off otherwise.")
@click.option("--extra-columns", default="", help="FN1, EN2, TN2: comma-separated cache files appended to the FF4 inputs (needs --future).")
@click.option("--ple", type=click.Choice(["", "quantile", "target", "periodic"]), default="", help="PL1-PL3: an embedding of every scalar candidate input.")
@click.option("--pair-drop", default=0.0, help="TR3: share of candidate-event pairs whose pair features are zeroed in training.")
@click.option("--interests", default=0, help="AR4: number of learned interest tokens pooled from the history.")
@click.option("--optimizer", "optimizer_kind", type=click.Choice(["adamw", "muon"]), default="adamw", help="TR1: Muon for the matrices of the blocks, AdamW for the rest.")
@click.option("--pair-category", is_flag=True, help="P3: a learned low-rank table (event category -> candidate category) as a pair feature.")
@click.option("--domain-weight", default=0.0, help="N4: weight of the train vs val/test classifier behind a gradient reversal.")
@click.option("--future-positives", default=0.0, help="N3: weight of the pass with events after the feed as positives (eda/18_future_positives.py).")
@click.option("--future-hide", default=0.0, help="F7m: share of the train feeds that lose the FF4 later-show inputs.")
@click.option("--future-variant", default="", help="F7h: \"h\" = FF4 inputs with a horizon (future_horizon.py).")
@click.option("--future-extra", is_flag=True, help="FF5: 16 more inputs of the f5 trajectory (future_f5.py --extra); needs --future.")
@click.option("--future", is_flag=True, help="FF4: the f5 counter of the item in other feeds of the split (future_f5.py) as candidate inputs.")
@click.option("--clusters", default=0, help="Line K: number of micro-categories (clusters.py); their learned vectors go into candidate and event tokens.")
@click.option("--cluster-pairs", is_flag=True, help="K2: \"same micro-category\" as a pair feature of both attentions.")
@click.option("--feed-ranks", is_flag=True, help="N1: percentiles of f1..f5, the user cosine and the history similarities inside the feed as inputs.")
@click.option("--next-wide", default=0, help="N2: this many extra negatives from other feeds of the batch in the next-event task.")
@click.option("--neighbour-source", default="neigh", help="S1: \"oldh\" = the user's old history (old_history.py) in the neighbour block.")
@click.option("--neighbour-items", is_flag=True, help="Line C: items of similar users (neighbour_items.py) as a second set of tokens.")
@click.option("--later-positives", type=click.Choice(["", "drop", "positive"]), default="", help="A4: candidates without a click seen in the next history of the user (eda/16_later.py): out of the softmax, or positives.")
@click.option("--event-repeats", is_flag=True, help="D2: repeats of the event item in the history and whether it has a strong event, in the event token.")
@click.option("--time-token", is_flag=True, help="Hour and weekday of the feed added to the user token.")
@click.option("--position-tower", is_flag=True, help="Additive bias by production position at training, dropped at inference.")
@click.option("--end-bias", is_flag=True, help="EB1: additive bias by the place from the end of the feed (8 cells), training only.")
@click.option("--end-by-length", is_flag=True, help="EB3: --end-bias has its own table for feeds whose last shown place is <= 29 / 30 / >= 31.")
@click.option("--random-feeds", default="", help="EB4: per-feed float32 .npy in train cache feed order (e.g. RP4 posterior); feeds above --random-threshold are randomized.")
@click.option("--random-threshold", default=0.8)
@click.option("--random-scope", type=click.Choice(["", "pos", "both"]), default="", help="EB4: tables learned on randomized feeds only: the position tower, or also the end bias.")
@click.option("--stop-weight", default=0.0, help="SP1: the not-clicked candidate at the stop point of the train log becomes a soft positive with this target (< 0: out of the softmax).")
@click.option("--pos-exact", is_flag=True, help="EB1: the position tower has one cell per place 0..301 instead of buckets.")
@click.option("--position-dropout", default=0.0, help="Share of feeds trained without the position bias.")
@click.option("--click-weight-cap", default=None, type=float, help="Weigh clicks by inverse relative click rate of their position, capped.")
@click.option("--below-click-weight", default=None, type=float, help="Weight of negatives below the last click of the feed in the softmax.")
@click.option("--epoch-average", default=0, help="SE4: also predict with the equal mean of the weights at the ends of the last K epochs (val-swa.parquet, holdout-swa.parquet).")
@click.option("--ema", default=0.0, help="Decay of the weight average used for prediction; raw-weight predictions go to val-raw.parquet.")
@click.option("--user-flag", is_flag=True, help="Tell the model whether the user is identified (user_id != 0).")
@click.option("--item-stats", default=0, help="Number of item popularity inputs from item_stats.py (first columns of stats.npy); 0 = off.")
@click.option("--collab", default="", help="Votes of users with a similar history as candidate inputs: name of the file from collab.py (collab), empty = off.")
@click.option("--pretrain-epochs", default=0, help="Epochs of membership pretraining (own candidates against ones mixed in from other feeds) before the click training.")
@click.option("--pretrain-unlabeled", is_flag=True, help="Pretraining also on the val and test feeds (no labels are used).")
@click.option("--member-hard", is_flag=True, help="S5: membership task with foreign candidates of the same category.")
@click.option("--prod-order", default=0.0, help="S4: weight of the production order among non-clicked train candidates as a second listwise target.")
@click.option("--member-weight", default=0.0, help="Membership loss as an auxiliary task during the click training, with this weight.")
@click.option("--item-memory", default=0, help="Trainable vectors for the most frequent train items: number of items (slot.npy from item_memory.py); 0 = off.")
@click.option("--memory-width", default=MEMORY_WIDTH, help="Size of an item memory vector.")
@click.option("--memory-history/--memory-candidates-only", default=True, help="Item memory for history events too, or for candidates only.")
@click.option("--retrieval", default=0, help="RT1: depth of the retrieval of the most similar history items per candidate (16 in the public solution write-up); 0 = off.")
@click.option("--history-f", is_flag=True, help="HF1 (29.11): item-level f1..f5 of every history event's item (hf.npy, hist_f.py) in the event token.")
@click.option("--regime-flag", is_flag=True, help="RG1 (29.11): the RP4 posterior (random-order feed) as an input of every candidate; val / test get 1 (train M only).")
@click.option("--random-weight", default=1.0, help="RW1 (28.11, TRC1): loss weight of random-order train feeds (RP4 posterior > 0.8; train M only).")
@click.option("--random-soft", is_flag=True, help="RW1: weight 1 + (w - 1) x posterior instead of the P > 0.8 cut.")
@click.option("--size-pos", is_flag=True, help="SP1 (28.11): with --own-size, a train feed's size is max(pos) + 1 (lists without the filtered gaps, as in val / test).")
@click.option("--own-size", is_flag=True, help="OS1 (review 28.11): the size input of the network is log1p(own candidates), not log1p(batch width).")
@click.option("--decay-scope", type=click.Choice(["all", "matrices"]), default="all", help="WD4 (review 28.11): weight decay on every parameter (as before) or only on the weights of Linear and Embedding layers.")
@click.option("--schedule", "schedule_kind", type=click.Choice(["cosine", "wsd", "constant", "decay"]), default="cosine", help="WS1: learning-rate schedule; wsd = warm-up, constant, linear decay over the last --decay-share. ES1: constant = warm-up then flat (a trunk, with --save-at); decay is set by --resume.")
@click.option("--save-at", default="", help="ES1: epoch fractions (e.g. 6.4,8,9.6) at which the weights, optimizer and step are saved to runs/<name>-ckpt/; training stops after the last one.")
@click.option("--resume", "resume_from", default="", help="ES1: a --save-at checkpoint; the run continues from it with a linear decay to 3%% over --decay-epochs (a branch).")
@click.option("--decay-epochs", default=0.0, help="ES1: length of the branch decay in epochs.")
@click.option("--soup", default="", help="ES2: comma-separated model.pt / checkpoint files of branches of one trunk; their weights are averaged and predicted, no training (use --epochs 1).")
@click.option("--decay-share", default=0.2)
@click.option("--aux-listwise", is_flag=True, help="AUX1: the --aux-position head learns softmax(-pos / 10) listwise instead of the MSE of the rank.")
@click.option("--aux-temperature", default=10.0, help="AUXT1 (4.12): the slope of the listwise head target softmax(-pos / T); 10 = the AUX1 default.")
@click.option("--aux-position", default=0.0, help="Weight of the auxiliary loss: predict the production rank of a candidate (train only); 0 = off.")
@click.option("--shift-weight", default="", help="Importance weights of train under the candidate-set shift to val (shift_weights.py): candidates, feeds, empty = off.")
@click.option("--f-flags", is_flag=True, help="Flags for the boundary values of f1..f5.")
@click.option("--f-bins", default=0, help="Piecewise-linear encoding of f1..f5 with this many quantile bins; 0 = off.")
@click.option("--mask-missing", is_flag=True, help="History events without an item vector: out of the similarity summaries, flagged in the event token.")
@click.option("--fused/--no-fused", default=False, help="Speed: fused AdamW.")
@click.option("--cached-summary", is_flag=True, help="Speed: similarity summaries computed once and cached instead of every step.")
@click.option("--compile/--no-compile", "compiled", default=False)
@click.option("--test", is_flag=True)
def main(name, size, mode, seed, order_seed, epochs, learning_rate, weight_decay, width, layers, dropout, loss, loss_temperature, approx_weight, tokens, max_feeds, no_history, norm_inputs, history_layers, attention_bias, pair_extra, pair_learned, self_bias, no_self, thin_candidates, hide_votes, hide_stats, thin_history, recent_days, next_weight, next_share, next_pretrain, next_signature, next_positives, next_unlabeled, next_unlabeled_weight, val_fold, val_weight, pseudo, pseudo_top, init_from, member_hard, prod_order, neighbour_source, split_feeds, history_shift, f_warp, vector_noise, block_drop, drop_event_kind, near_duplicates, self_learned, pair_projections, heads, ffn, smoothing, warmup, user_stats, event_repeats, future, future_hide, future_variant, future_extra, future_positives, domain_weight, clusters, cluster_pairs, feed_ranks, next_wide, neighbour_items, later_positives, pair_asym, pair_typed, pair_category, time_token, position_tower, position_dropout, end_bias, pos_exact, end_by_length, random_feeds, random_threshold, random_scope, stop_weight, click_weight_cap, below_click_weight, ema, user_flag, item_stats, collab, pretrain_epochs, pretrain_unlabeled, member_weight, item_memory, memory_width, memory_history, aux_position, shift_weight, f_flags, f_bins, mask_missing, fused, cached_summary, compiled, test, pair_values, cross_scalars, feed_history, interests, optimizer_kind, pair_drop, ple, extra_columns, graphs, compact_table, future_resample, pair_ple, self_ple, pair_position, attention_gate, maxsim, ple_bins, ple_dim, graph_step, host_table, smoke, profile, fast_pairs, val_every, embed_next, embed_main, ple_by_type, history_buckets, history_temper, qk_norm, future_gate, history_stats, drop_path, self_diff, category_film, within_weight, deep_ndcg, deep_from, asym_pos, asym_cap, feed_counts, user_mlp, kernel_pairs, history_fill, second_pass, oof_fold, event_drop, history_crop, min_day, lag_mix, volume_norm, length_weight, pos_rank, tower_cap, split_exact, candidate_drop, split_share, split_min, adjacent_weight, adjacent_span, val_train_fresh, split_val, epoch_average, split_full_width, teacher, teacher_weight, teacher_temperature, aux_listwise, schedule_kind, decay_share, retrieval, save_at, resume_from, decay_epochs, soup, decay_scope, own_size, size_pos, random_weight, random_soft, regime_flag, history_f, teacher_val_weight, user_fraction, tail_bank, tail_tokens, attn_mass, pointwise_attn, field_se, causal_layers, dense_next, aux_skip_random, diff_attn, aux_temperature):
    global AUX_TEMPERATURE
    AUX_TEMPERATURE = aux_temperature  # AUXT1 (4.12)
    option_names = list(locals())  # review 28.11: every command-line option goes to run.json and model.pt (teacher, epoch_average, ... were missing)
    if graphs is None:  # L: graphs by default; the vector table goes to RAM and only its used rows are kept, so the graphs fit on 16 GB
        graphs = size == "L"
        if graphs:
            host_table, compact_table = True, True
    output = RUNS / name
    if output.exists():
        raise FileExistsError(output)
    # REP2 (30.11): code, launcher, argv, versions and input hashes as of the start
    captured = repro.capture(
        inputs=[cache_folder("train", size) / f"{teacher}.npy" if teacher else None,
                cache_folder("val", None) / f"{teacher}.npy" if teacher and teacher_val_weight else None,
                Path(resume_from) if resume_from else None, Path(init_from) if init_from else None],
        folders=[cache_folder("train", size), cache_folder("val", None), cache_folder("test", None)])
    config = dict(name=name, engine="nn", size=size, mode=mode, seed=seed, order_seed=order_seed, epochs=epochs, learning_rate=learning_rate, weight_decay=weight_decay,
                  width=width, layers=layers, dropout=dropout, loss=loss, loss_temperature=loss_temperature, approx_weight=approx_weight, tokens=tokens, max_feeds=max_feeds, no_history=no_history, user_flag=user_flag, norm_inputs=norm_inputs,
                  position_tower=position_tower, position_dropout=position_dropout, end_bias=end_bias, pos_exact=pos_exact, end_by_length=end_by_length, random_feeds=random_feeds, random_threshold=random_threshold, random_scope=random_scope, stop_weight=stop_weight, click_weight_cap=click_weight_cap, below_click_weight=below_click_weight, ema=ema,
                  history_layers=history_layers, attention_bias=attention_bias, pair_extra=pair_extra, pair_learned=pair_learned, self_bias=self_bias, no_self=no_self, thin_candidates=thin_candidates, hide_votes=hide_votes, hide_stats=hide_stats, thin_history=thin_history, recent_days=recent_days, next_weight=next_weight, next_share=next_share, next_pretrain=next_pretrain, next_task=bool(next_weight or next_pretrain), next_signature=next_signature, next_positives=next_positives, next_unlabeled=next_unlabeled, next_unlabeled_weight=next_unlabeled_weight, val_fold=val_fold, val_weight=val_weight, pseudo=pseudo, pseudo_top=pseudo_top, init_from=init_from, member_hard=member_hard, prod_order=prod_order, neighbour_source=neighbour_source, split_feeds=split_feeds, history_shift=history_shift, f_warp=f_warp, vector_noise=vector_noise, block_drop=block_drop, drop_event_kind=drop_event_kind, near_duplicates=near_duplicates, self_learned=self_learned, pair_projections=pair_projections, heads=heads, ffn=ffn, smoothing=smoothing, warmup=warmup, user_stats=user_stats, event_repeats=event_repeats, later_positives=later_positives, neighbour_items=neighbour_items, future=future, future_extra=future_extra, future_positives=future_positives, domain=bool(domain_weight), future_hide=future_hide, future_variant=future_variant, future_width={"h": 9, "t": 12, "q": 9}.get(future_variant, 8) + sum(np.load(cache_folder("train", size) / f"{column}.npy", mmap_mode="r").shape[1] for column in extra_columns.split(",") if column), extra_columns=extra_columns, clusters=clusters, cluster_pairs=cluster_pairs, feed_ranks=feed_ranks, next_wide=next_wide, pair_asym=pair_asym, pair_typed=pair_typed, pair_category=pair_category, time_token=time_token, cached_summary=cached_summary, compiled=compiled, fused=fused, item_stats=item_stats, f_flags=f_flags, f_bins=f_bins, mask_missing=mask_missing, collab=collab, shift_weight=shift_weight, aux_position=aux_position, item_memory=item_memory, memory_width=memory_width, memory_history=memory_history,
                  pretrain_epochs=pretrain_epochs, pretrain_unlabeled=pretrain_unlabeled, member_weight=member_weight, member=bool(pretrain_epochs or member_weight),
                  pair_values=pair_values, cross_scalars=cross_scalars, feed_history=feed_history, interests=interests, tail_bank=tail_bank, tail_tokens=tail_tokens, optimizer=optimizer_kind, pair_drop=pair_drop, ple=ple, pair_ple=pair_ple, self_ple=self_ple, pair_position=pair_position, ple_by_type=ple_by_type, attention_gate=attention_gate, maxsim=maxsim, history_temper=history_temper, qk_norm=qk_norm, attn_mass=attn_mass, pointwise_attn=pointwise_attn, field_se=field_se, future_gate=future_gate, history_stats=history_stats, drop_path=drop_path, self_diff=self_diff, category_film=category_film, within_weight=within_weight, deep_ndcg=deep_ndcg, deep_from=deep_from, asym_pos=asym_pos, asym_cap=asym_cap, feed_counts=feed_counts, user_mlp=user_mlp, kernel_pairs=kernel_pairs, history_fill=history_fill, second_pass=second_pass, oof_fold=oof_fold, event_drop=event_drop, history_crop=history_crop, min_day=min_day, lag_mix=lag_mix, volume_norm=volume_norm, pos_rank=pos_rank, tower_cap=tower_cap, length_weight=length_weight, retrieval=retrieval)
    config.update(ple_bins=ple_bins, ple_dim=ple_dim, graph_step=graph_step, host_table=host_table, fast_pairs=fast_pairs, val_every=val_every, embed_next=embed_next, embed_main=embed_main, history_buckets=history_buckets)
    values_ = locals()
    config.update({k: values_[k] for k in option_names if k not in config})
    torch.manual_seed(seed)
    generator = np.random.default_rng(seed if order_seed is None else order_seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    started = time.time()
    cached = (lambda split, part=None: cache_folder(split, part)) if cached_summary else (lambda split, part=None: None)
    global FUTURE_VARIANT, MEMBER_HARD, NEIGH_SOURCE, EXTRA_COLUMNS, COMPACT_TABLE
    global PLE_BINS, PLE_DIM, GRAPH_BUCKETS, HOST_TABLE, FAST_PAIRS, HISTORY_BUCKETS
    global HISTORY_STATS, HISTORY_FILL, LAG_MIX, VOLUME_NORM, VOLUME_STALE
    HISTORY_FILL, LAG_MIX, VOLUME_NORM, VOLUME_STALE = history_fill, lag_mix, volume_norm, mode == "stale"
    global TOWER_CAP
    TOWER_CAP = tower_cap
    global SPLIT_EXACT, CANDIDATE_DROP, SPLIT_SHARE, SPLIT_MIN, SPLIT_FULL_WIDTH, SCHEDULE, DECAY_SHARE, DECAY_SCOPE, OWN_SIZE, SIZE_POS
    if resume_from:  # ES1: a branch decays from the trunk's rate; the epoch count covers the decay
        assert decay_epochs > 0 and not save_at, "--resume needs --decay-epochs"
        schedule_kind, epochs = "decay", int(math.ceil(decay_epochs))
        if order_seed is None:  # not the trunk's first-epoch order again
            order_seed = seed + 1000
        generator = np.random.default_rng(order_seed)
    SCHEDULE, DECAY_SHARE = schedule_kind, decay_share
    DECAY_SCOPE = decay_scope
    OWN_SIZE = own_size
    assert own_size or not size_pos, "--size-pos needs --own-size"
    SIZE_POS = size_pos
    config.update(schedule=schedule_kind, decay_share=decay_share, epochs=epochs, order_seed=order_seed, save_at=save_at, resume_from=resume_from, decay_epochs=decay_epochs, soup=soup)
    SPLIT_EXACT, CANDIDATE_DROP, SPLIT_SHARE, SPLIT_MIN, SPLIT_FULL_WIDTH = split_exact, candidate_drop, split_share, split_min, split_full_width
    HOST_TABLE, FAST_PAIRS, HISTORY_BUCKETS, HISTORY_STATS = host_table, fast_pairs, history_buckets, history_stats
    global HISTORY_F
    HISTORY_F = history_f
    GRAPH_BUCKETS = sorted({int(round(8 * graph_step ** power)) for power in range(200) if 8 * graph_step ** power < 1e6})
    PLE_BINS, PLE_DIM = ple_bins, ple_dim
    EXTRA_COLUMNS, COMPACT_TABLE = extra_columns, compact_table
    NEIGH_SOURCE = neighbour_source
    if neighbour_items:  # NA1 (29.11): the neighbour-events source carries 4 channels per token
        config["neighbour_channels"] = int(np.load(cache_folder("train", size) / f"{NEIGH_SOURCE}_score.npy", mmap_mode="r").shape[-1])
    FUTURE_VARIANT = future_variant
    MEMBER_HARD = member_hard
    raw_train = prepare("train", size)
    if stop_weight:  # SP1
        assert not later_positives, "SP1 reuses the later_pos field"
        flags = stop_flags(raw_train["pos"], raw_train["target"], raw_train["offsets"])
        raw_train = {**raw_train, "later_pos": flags}
        click.echo(f"SP1: {int(flags.sum())} stop-point candidates ({flags.sum() / (len(raw_train['offsets']) - 1):.2f} per feed), target {stop_weight}")
    if random_scope:  # EB4
        assert random_feeds and not (pos_rank or aux_position or prod_order or asym_pos or asym_cap > 1 or adjacent_weight or below_click_weight or click_weight_cap or length_weight), "EB4: pos is marked, other users of pos are off"
        marked = np.load(random_feeds) > random_threshold
        assert len(marked) == len(raw_train["offsets"]) - 1, "EB4: --random-feeds must follow the train cache feed order"
        raw_train = {**raw_train, "pos": (raw_train["pos"].astype(np.int32) + RANDOM_MARK * np.repeat(marked, np.diff(raw_train["offsets"]))).astype(np.int16)}
        click.echo(f"EB4: {int(marked.sum())} randomized feeds ({marked.mean():.1%}) teach the {random_scope} table(s)")
    if aux_skip_random:  # AUXR1: the production-order head does not learn on randomized train feeds
        assert random_feeds and aux_position and aux_listwise and not (random_scope or pos_rank or prod_order or asym_pos or asym_cap > 1 or adjacent_weight or below_click_weight or click_weight_cap or length_weight or size_pos), "AUXR1: pos is marked, other users of pos are off"
        marked = np.load(random_feeds) > random_threshold
        assert len(marked) == len(raw_train["offsets"]) - 1, "AUXR1: --random-feeds must follow the train cache feed order"
        raw_train = {**raw_train, "pos": (raw_train["pos"].astype(np.int32) + RANDOM_MARK * np.repeat(marked, np.diff(raw_train["offsets"]))).astype(np.int16)}
        click.echo(f"AUXR1: {int(marked.sum())} randomized train feeds ({marked.mean():.1%}) do not teach the production-order head")
    if pos_rank:  # PT5
        raw_train = {**raw_train, "pos": pos_ranks(raw_train["pos"], raw_train["offsets"])}
    if length_weight:  # LN2: the weights travel in the second column of "shift" (the B2 feed-weight path)
        raw_train = {**raw_train, "shift": length_weights(raw_train["pos"], raw_train["offsets"], length_weight)}
        shift_weight = "feeds"
    train = Split("train", raw_train, host=size != "S", cached_summary=cached("train", size), item_stats=item_stats, mask_missing=mask_missing, collab=collab, shift=bool(shift_weight), item_memory=bool(item_memory), neighbours=neighbour_items, clusters=clusters, future=future, future_extra=future_extra, future_positives=bool(future_positives))
    if teacher:  # KD1: mean logit of trained runs on every train row (teacher.py), a soft target inside the feed
        train.data["teacher"] = torch.from_numpy(np.load(cache_folder("train", size) / f"{teacher}.npy").astype(np.float32)).to(train.store)
        click.echo(f"KD1: teacher {teacher}, weight {teacher_weight}, temperature {teacher_temperature}")
    if random_weight != 1.0:  # RW1 (28.11, TRC1): random-order train feeds (RP4 posterior) weigh more in the main loss
        posterior_feeds = np.load(cache_folder("train", "M") / "feed_id.npy")
        assert size == "M" and np.array_equal(posterior_feeds, train.feed_id), "RW1: the RP4 posterior exists for train M only"
        posterior = np.load(RANDOM_POSTERIOR).astype(np.float32)
        assert len(posterior) == len(train.feed_id), "RW1: the posterior does not match the train M feeds"  # REV3
        assert not (length_weight or shift_weight or loss != "list" or approx_weight), "RW1: these loss paths ignore the feed weights (REV3)"
        share = posterior if random_soft else (posterior > 0.8).astype(np.float32)
        weights = 1.0 + (random_weight - 1.0) * share
        train.data["feedw"] = torch.from_numpy(weights).to(train.store)
        click.echo(f"RW1: random-feed weight {random_weight} ({'soft, x posterior' if random_soft else 'P > 0.8'}): {(share > 0.5).mean():.1%} of feeds weigh more, they get {(weights * share).sum() / weights.sum():.1%} of the loss weight")
    if regime_flag:  # RG1 (29.11, TRC1): the network learns production and random-order relations apart; val / test get 1
        posterior_feeds = np.load(cache_folder("train", "M") / "feed_id.npy")
        assert size == "M" and np.array_equal(posterior_feeds, train.feed_id), "RG1: the RP4 posterior exists for train M only"
        assert len(np.load(RANDOM_POSTERIOR, mmap_mode="r")) == len(train.feed_id), "RG1: the posterior does not match the train M feeds"  # REV3
        train.data["regime"] = torch.from_numpy(np.load(RANDOM_POSTERIOR).astype(np.float32)).to(train.store)
        click.echo(f"RG1: regime input = RP4 posterior, mean {train.data['regime'].float().mean():.3f} on train, 1 on val / test")
    val_data = prepare("val", None)
    fresh_rows = None
    if val_train_fresh and mode == "stale" and 0 <= val_fold < validation.N_FOLDS:
        # PB1 (23.11): the submission trains on val rows with features 3 days behind (as train) and predicts test with
        # features 6-9 days behind. Here the val training folds keep their fresh features and only the measured fold
        # gets the -stale ones, so the out-of-fold score sees the same lag mismatch as the submission.
        feed_fold = pl.DataFrame({"feed_id": val_data["feed_id"]}).join(validation.val_feeds().select("feed_id", "fold"), on="feed_id", how="left")["fold"].to_numpy()
        fresh_rows = np.repeat(feed_fold != val_fold, np.diff(val_data["offsets"]))
        click.echo(f"PB1: val training folds keep fresh features ({fresh_rows.mean():.1%} of the val candidates), the measured fold gets -stale")

    def stale_of(name):
        stale = val_data[f"{name}-stale"]
        if fresh_rows is None:
            return stale
        fresh = np.asarray(val_data[name])
        return np.where(fresh_rows.reshape(-1, *([1] * (fresh.ndim - 1))), fresh, np.asarray(stale))

    if item_stats and mode == "stale":  # counts for val from the train that the stale model sees
        val_data["stats"] = stale_of("stats")
    if collab and mode == "stale":
        val_data[collab] = stale_of(collab)
    for column in (extra_columns.split(",") if extra_columns and mode == "stale" else []):  # neighbours of val from the train that the stale model sees
        if f"{column}-stale" in val_data:
            val_data[column] = stale_of(column)
    if history_stats and mode == "stale":
        val_data["hstats"] = stale_of("hstats")
    if neighbour_items and mode == "stale" and NEIGH_SOURCE != "neigh":
        for name in ("item", "score", "table"):
            if f"{NEIGH_SOURCE}_{name}-stale" in val_data:
                val_data[f"{NEIGH_SOURCE}_{name}"] = val_data[f"{NEIGH_SOURCE}_{name}-stale"]
    if neighbour_items and mode == "stale" and NEIGH_SOURCE == "neigh":  # neighbours of val from the train that the stale model sees
        for name in ("neigh_item", "neigh_score", "neigh_table"):
            val_data[name] = val_data[f"{name}-stale"]
    val = Split("val", val_data, cached_summary=cached("val"), item_stats=item_stats, mask_missing=mask_missing, collab=collab, item_memory=bool(item_memory), neighbours=neighbour_items, clusters=clusters, future=future, future_extra=future_extra)
    if teacher_val_weight:  # TV1: the teacher on the labeled val feeds (rows in val cache order, as train)
        assert teacher and val_fold >= 0, "--teacher-val-weight needs --teacher and --val-fold"
        values = np.load(cache_folder("val", None) / f"{teacher}.npy").astype(np.float32)
        assert len(values) == len(val.item_id), ("TV1: the val teacher does not match the val cache", len(values), len(val.item_id))
        val.data["teacher"] = torch.from_numpy(values).to(val.store)
        click.echo(f"TV1: val teacher {teacher}, weight {teacher_val_weight} on the labeled val feeds")
    timestamps = pl.DataFrame({"timestamp": train.timestamp}).with_row_index("feed")
    allowed = timestamps.filter(validation.train_filter(mode))["feed"].to_numpy().astype(np.int64)
    if min_day:  # SC2: the first days of the window have no lagged statistics yet (all counts zero)
        feed_day = (train.timestamp.astype(np.int64) + 3 * 3600) // 86400  # MSK day, as item_stats.day_of
        allowed = allowed[feed_day[allowed] >= feed_day.min() + min_day]
    if oof_fold >= 0:  # AG22n: train on the users of the other fold only; the feeds of this fold are scored at the end
        fold_of_feed = oof_folds(size)
        allowed = allowed[fold_of_feed[allowed] != oof_fold]
    if user_fraction < 1.0:  # BG1: this seed sees only a hashed share of the people
        kept = user_sample(size, user_fraction, seed, train.feed_id)
        before = len(allowed)
        allowed = allowed[kept[allowed]]
        click.echo(f"BG1: user fraction {user_fraction} (seed {seed}): {len(allowed)} of {before} train feeds kept ({len(allowed) / before:.1%})")
    click.echo(f"train {len(allowed)} feeds, {int(train.sizes[allowed].sum())} candidates, loaded in {time.time() - started:.0f}s")

    if collab:
        config["collab_width"] = train.data["collab"].shape[1]
    model = build(config).cuda()
    if init_from:  # fast checks: start from a trained model, new inputs at zero
        added = warm_start(model, torch.load(RUNS / init_from / "model.pt", map_location="cuda", weights_only=False), config)
        click.echo(f"warm start from {init_from}; new input blocks: {added or 'none'}")
    resumed = None
    if resume_from:  # ES1: the trunk's weights (PLE edges included, so no new calibration) and later its optimizer state
        resumed = torch.load(resume_from, map_location="cuda", weights_only=False)
        model.load_state_dict(resumed["state_dict"])
        click.echo(f"ES1: branch from {resume_from} (trunk epoch {resumed['epoch_fraction']}, step {resumed['step']}), decay over {decay_epochs} epochs")
    if soup:  # ES2: equal average of the weights of branches of one trunk (same start point, so the average stays in one basin)
        assert not resume_from and not save_at and epochs == 1, "--soup: predict only, --epochs 1"
        states = [torch.load(path, map_location="cuda", weights_only=False)["state_dict"] for path in soup.split(",")]
        mean = {key: (torch.stack([state[key].float() for state in states]).mean(0).to(value.dtype) if value.is_floating_point() else value) for key, value in states[0].items()}
        model.load_state_dict(mean)
        resumed = {"soup": True}  # no PLE calibration: the edges come with the weights
        click.echo(f"ES2: weight average of {len(states)} models: {soup}")
    if ple and resumed is None:
        calibrate_ple(model, train, allowed, config)
    if f_bins:
        sample = torch.randint(len(train.data["floats"]), (2_000_000,), generator=torch.Generator().manual_seed(0))
        model.set_edges(train.data["floats"][sample.to(train.data["floats"].device)].cuda())
    average = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(ema)) if ema else None
    # SE4 (23.11): equal average of the weights at the ends of the last `epoch_average` epochs (SWA over epochs), predicted
    # next to the normal weights: val-swa.parquet and holdout-swa.parquet, a paired comparison inside one run.
    epoch_mean = torch.optim.swa_utils.AveragedModel(model) if epoch_average else None
    click_weight = None
    if click_weight_cap is not None:
        position, clicked = train.data["pos"].long().clamp(0, 300).cpu(), train.data["target"].float().cpu()
        rate = torch.bincount(position, weights=clicked, minlength=301) / torch.bincount(position, minlength=301).clamp_min(1)
        click_weight = (rate[0] / rate.clamp_min(1e-6)).clamp(1, click_weight_cap).cuda()
    asym_tables = None
    if asym_pos or asym_cap > 1:  # AP1: examination curve e(place) from the click rate by place in train
        position, clicked = train.data["pos"].long().clamp(0, 300).cpu(), train.data["target"].float().cpu()
        rate = torch.bincount(position, weights=clicked, minlength=301) / torch.bincount(position, minlength=301).clamp_min(1)
        examination = (rate / rate[0].clamp_min(1e-6)).clamp(0.05, 1.0)
        asym_tables = ((1 / examination).clamp(1, asym_cap).cuda(), (asym_pos * torch.log(examination)).cuda())
        click.echo(f"AP1: examination at places 0/5/20/50/100: " + " ".join(f"{examination[k]:.3f}" for k in (0, 5, 20, 50, 100)) + f"; negatives weight e^{asym_pos}, clicks 1/e capped at {asym_cap}")
    runner = torch.compile(model) if compiled else model
    pretrain_report = []
    if pretrain_epochs:
        sources = [(train, allowed)]
        if pretrain_unlabeled:
            tested_early = Split("test", prepare("test", None), cached_summary=cached("test"), item_stats=item_stats, mask_missing=mask_missing, collab=collab, item_memory=bool(item_memory), future=future, future_extra=future_extra)
            sources += [(val, np.arange(len(val.sizes))), (tested_early, np.arange(len(tested_early.sizes)))]
        plan = lambda: [(split, split.batches(feeds, tokens // 2, max_feeds // 2, True, generator)) for split, feeds in sources]
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay, fused=fused)
        total_steps = sum(len(chunks) for _, chunks in plan()) * pretrain_epochs
        schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=learning_rate, total_steps=int(total_steps * 1.02) + 10, pct_start=0.05, anneal_strategy="cos")
        started_pretrain = time.time()
        for epoch in range(1, pretrain_epochs + 1):
            model.train()
            total, count = torch.zeros((), device="cuda"), 0
            for split, chunks in plan():
                for batch in split.stream(chunks):
                    value = member_loss(runner, batch)
                    optimizer.zero_grad(set_to_none=True)
                    value.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    if schedule.last_epoch < schedule.total_steps - 1:
                        schedule.step()
                    total, count = total + value.detach(), count + 1
            pretrain_report.append({"pretrain_epoch": epoch, "member_loss": total.item() / max(count, 1), "seconds": round(time.time() - started_pretrain)})
            click.echo(json.dumps(pretrain_report[-1]))
        if pretrain_unlabeled:
            del tested_early
            torch.cuda.empty_cache()
    if next_pretrain:
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay, fused=fused)
        total_steps = len(train.batches(allowed, tokens, max_feeds, True, np.random.default_rng(0))) * next_pretrain
        schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=learning_rate, total_steps=int(total_steps * 1.02) + 10, pct_start=0.05, anneal_strategy="cos")
        started_pretrain = time.time()
        for epoch in range(1, next_pretrain + 1):
            model.train()
            total, count = torch.zeros((), device="cuda"), 0
            for batch in train.stream(train.batches(allowed, tokens, max_feeds, True, generator)):
                extra = next_batch(batch, 1.0)
                if extra is None:
                    continue
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = runner(extra)
                value = loss_function(loss, logits, extra, feed_weight=extra["weight"])
                optimizer.zero_grad(set_to_none=True)
                value.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                if schedule.last_epoch < schedule.total_steps - 1:
                    schedule.step()
                total, count = total + value.detach(), count + 1
            pretrain_report.append({"next_epoch": epoch, "next_loss": total.item() / max(count, 1), "seconds": round(time.time() - started_pretrain)})
            click.echo(json.dumps(pretrain_report[-1]))
    per_epoch = len(train.batches(allowed, tokens, max_feeds, True, np.random.default_rng(0)))
    steps = per_epoch * epochs
    save_steps, stop_step = {}, 0
    if save_at:  # ES1 trunk: checkpoints at these epoch fractions, stop after the last
        save_steps = {max(1, round(float(f) * per_epoch)): float(f) for f in save_at.split(",")}
        stop_step = max(save_steps)
        assert stop_step <= steps, "--epochs must cover the last --save-at point"
        (RUNS / f"{name}-ckpt").mkdir(parents=True, exist_ok=True)
    if resume_from:
        stop_step = max(1, round(decay_epochs * per_epoch))
        optimizer, schedule = make_optimizer(model, optimizer_kind, learning_rate, weight_decay, fused, stop_step, warmup)
        optimizer.load_state_dict(resumed["optimizer"])
        for group in optimizer.param_groups:  # the decay starts from the full rate
            group["lr"] = group["initial_lr"]
    else:
        optimizer, schedule = make_optimizer(model, optimizer_kind, learning_rate, weight_decay, fused, int(steps * 1.02) + 10, warmup)
    global_step, stop_now = 0, False

    def after_step() -> bool:
        """ES1: count the optimizer steps; save a trunk checkpoint where asked; True when the run should stop."""
        nonlocal global_step
        global_step += 1
        if global_step in save_steps:
            folder = RUNS / f"{name}-ckpt"
            fraction = save_steps[global_step]
            state = {"state_dict": model.state_dict(), "optimizer": optimizer.state_dict(), "config": config, "step": global_step, "epoch_fraction": fraction}
            torch.save(state, folder / f"ckpt-{fraction:g}.pt.partial")
            (folder / f"ckpt-{fraction:g}.pt.partial").replace(folder / f"ckpt-{fraction:g}.pt")
            click.echo(f"ES1: checkpoint at epoch {fraction:g} (step {global_step})")
        return bool(stop_step) and global_step >= stop_step
    keys = pl.DataFrame({"feed_id": np.repeat(val.feed_id, val.sizes), "item_id": val.item_id})
    target = pl.Series("target", val.data["target"].cpu().numpy())

    last_day = int(train.data["day"][torch.from_numpy(allowed).to(train.store)].max())
    train_per_batch = len(allowed) / len(train.batches(allowed, tokens, max_feeds, True, np.random.default_rng(0)))
    unlabeled = []  # (split, feeds): their histories give next-event examples, their labels are never read
    for source in filter(None, next_unlabeled.split(",")):
        if source == "holdout":
            assert mode == "stale"
            unlabeled.append((train, np.flatnonzero(train.timestamp >= validation.TRAIN_CUTOFFS["stale"])))
        elif source == "val":
            unlabeled.append((val, np.arange(len(val.sizes))))
        elif source == "test":
            # Without the test feeds of val users: the history of a later feed holds the clicks of the val feed.
            users = lambda split: pl.concat([pl.read_parquet(part, columns=["feed_id", "user_id"]) for part in features.parts(split)])
            known = users("val").filter(pl.col("user_id") != 0)["user_id"].unique()
            leaking = users("test").filter(pl.col("user_id").is_in(known))["feed_id"].to_numpy()
            extra_test = Split("test", prepare("test", None), host=True, cached_summary=cached("test"), item_stats=item_stats, mask_missing=mask_missing, collab=collab, item_memory=bool(item_memory), future=future, future_extra=future_extra)
            unlabeled.append((extra_test, np.flatnonzero(~np.isin(extra_test.feed_id, leaking) if val_fold < validation.N_FOLDS else np.ones(len(extra_test.sizes), dtype=bool))))
        else:
            raise ValueError(source)
        click.echo(f"next-event task also on {source}: {len(unlabeled[-1][1])} feeds without labels, weight {next_unlabeled_weight}")
    domain_sources = []
    if domain_weight:  # N4: all val and test feeds, only their inputs
        domain_test = Split("test", prepare("test", None), host=True, cached_summary=cached("test"), item_stats=item_stats, mask_missing=mask_missing, collab=collab, item_memory=bool(item_memory), future=future, future_extra=future_extra)
        domain_sources = [(val, np.arange(len(val.sizes))), (domain_test, np.arange(len(domain_test.sizes)))]
        click.echo(f"domain alignment on {len(val.sizes)} val and {len(domain_test.sizes)} test feeds, weight {domain_weight}")
    measured = None  # val feeds the NDCG is computed on (None = all)
    if pseudo:  # N5: train on all val feeds with labels from a model's scores; the true labels stay in `target` for measuring
        scores = keys.join(pl.read_parquet(pseudo).select("feed_id", "item_id", "score"), on=["feed_id", "item_id"], how="left").with_columns(pl.col("score").fill_null(-1e9))
        top = scores.with_columns((pl.col("score").rank("ordinal", descending=True).over("feed_id") <= pseudo_top).alias("top"))["top"].to_numpy()
        val.data["target"] = torch.from_numpy(top.astype(np.int8)).to(val.data["target"].device).to(val.data["target"].dtype)
        val_train = np.arange(len(val.sizes))
        click.echo(f"pseudo-labels from {pseudo}: top {pseudo_top} of every val feed, {len(val_train)} feeds with weight {val_weight}; true val labels measure only")
    elif val_fold >= 0:
        # Labeled val feeds have the val/test candidate composition (E2); folds are by user, so no user is on both sides.
        folds = pl.DataFrame({"feed_id": val.feed_id}).join(validation.val_feeds().select("feed_id", "fold"), on="feed_id", how="left")["fold"].to_numpy()
        val_train = np.flatnonzero(folds != val_fold)
        measured = pl.DataFrame({"feed_id": val.feed_id[folds == val_fold]}) if val_fold < validation.N_FOLDS else None
        click.echo(f"val fold {val_fold}: training on {len(val_train)} labeled val feeds with weight {val_weight}, measuring on {0 if measured is None else len(measured)}")
    stepper = None
    if graphs:
        unsupported = dict(future_hide=future_hide, thin=thin_candidates or hide_votes or hide_stats or thin_history, augment=(split_feeds and not split_exact and (val_fold >= 0 or bool(pseudo))) or candidate_drop or history_shift or f_warp or vector_noise or block_drop or drop_event_kind,  # AU13 (event drop, crop) keeps the shapes: graphs work
                           
                           near_duplicates=near_duplicates, recent_days=recent_days, later_positives=later_positives, member_weight=member_weight, prod_order=prod_order, aux_regression=aux_position and not aux_listwise,
                           domain_weight=domain_weight, future_positives=future_positives, ema=ema, compiled=compiled, click_weight=click_weight_cap is not None,
                           below=below_click_weight is not None, shift=bool(shift_weight), next_wide=next_wide)
        assert not any(unsupported.values()), f"--graphs supports the plain step only: {[name for name, on in unsupported.items() if on]}"

        def compute(batch):
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                logits = model(batch)
            weight = batch["real"] * batch["feedw"] if "feedw" in batch else batch["real"]  # RW1
            if stop_weight:
                batch = apply_stop(batch, stop_weight)
            if asym_tables is not None and "pos" in batch:
                value = asym_position_loss(logits, batch, *asym_tables, feed_weight=weight)
            else:
                value = loss_function(loss, logits, batch, temperature=loss_temperature, approx_weight=approx_weight, feed_weight=weight, smoothing=smoothing)
            if teacher and "teacher" in batch:  # KD1: (1 - w) x clicks + w x softmax(teacher) = a mix of the two cross-entropies
                value = (1 - teacher_weight) * value + teacher_weight * teacher_loss(logits, batch, teacher_temperature, feed_weight=weight)
            if within_weight:
                value = value + within_weight * within_category_loss(logits, batch, feed_weight=weight)
            if adjacent_weight and "pos" in batch:
                value = value + adjacent_weight * adjacent_pair_loss(logits, batch, adjacent_span, feed_weight=weight)
            if deep_ndcg:
                value = value + deep_ndcg * deep_ndcg_loss(logits, batch, deep_from, feed_weight=weight)
            if embed_main:
                value = value + embed_main * embedding_loss(logits, batch, feed_weight=weight)
            if aux_position and aux_listwise and "pos" in batch:  # AUX1 under graphs (30.11)
                value = value + aux_position * listwise_depth_loss_weighted(model.predicted_depth, batch, weight, AUX_TEMPERATURE)
            if dense_next and causal_layers:  # DNX1
                value = value + dense_next * model.dense_loss
            value.backward()
            if next_weight:
                extra = next_batch(batch, next_share, signature=next_signature, positives=next_positives)
                extra["weight"] = extra["weight"] * extra.pop("real")  # dummy feeds never count
                with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    next_logits = model(extra)
                next_value = next_weight * loss_function(loss, next_logits, extra, feed_weight=extra["weight"])
                if embed_next:
                    next_value = next_value + next_weight * embed_next * embedding_loss(next_logits, extra, feed_weight=extra["weight"])
                next_value.backward()
                value = value + next_value.detach()
            return value.detach()

        stepper = GraphStep(model, compute, tokens, max_feeds)
        stepper.split = split_feeds
        if val_fold >= 0 or pseudo or unlabeled:  # NU1 (30.11): eager next-event passes on feeds without labels too
            # Eager passes (labeled val) between replays leave the .grad tensors on the legacy stream; a graph captured after
            # them fails ("operation would make the legacy stream depend on a capturing blocking stream"). So every shape the
            # training feeds can take is captured now, before the first step: one batch of the feeds of each width bucket.
            bucket_index = np.searchsorted(np.asarray(GRAPH_BUCKETS), train.sizes[allowed])
            steps = history_step(train.history_length[allowed]) if HISTORY_BUCKETS else np.zeros(len(allowed), dtype=np.int64)
            for index, step_value in sorted(set(zip(bucket_index.tolist(), steps.tolist()))):
                bucket = GRAPH_BUCKETS[index]
                feeds = allowed[(bucket_index == index) & (steps == step_value)][: stepper.shape(bucket)[0]]
                whole = train.finish(train.cut(feeds))
                if split_feeds:  # AU1g: the shape the step will see, a split batch of the bucket's width
                    stepper.ensure(augment_more(whole, True, 0, 0, 0, 0, 0), whole["mask"].shape[1])
                else:
                    stepper.ensure(whole)
            torch._foreach_zero_(stepper.grads)
            click.echo(f"graphs captured in advance: {len(stepper.graphs)}")
    meter, history, fit_started = GpuMeter(), [], time.time()
    # While the graphs live their pool stays reserved: the eager prediction (up to 1024 feeds a batch) gets a quarter of the
    # tokens (full batches on top of the pool paged on the 16 GB card at home, SP13). After training the graphs are freed.
    predict_tokens = tokens // 4 if stepper is not None else tokens
    if future_resample:
        assert future and not future_extra, "--future-resample: FF4 inputs (+ --extra-columns) only"

    def future_draw(file: str) -> torch.Tensor:
        """FR1 / FR2: one draw of the FF4 train inputs with the --extra-columns appended, as Split does for the first one."""
        base = np.load(cache_folder("train", size) / f"{file}.npy")
        if EXTRA_COLUMNS:
            base = np.concatenate([base] + [np.asarray(train.raw[column]).astype(base.dtype) for column in EXTRA_COLUMNS.split(",")], axis=1)
        return torch.from_numpy(base).to(train.data["future"].device)
    for epoch in range(1, epochs + 1):
        model.train()
        if future_resample:  # FR1: another draw of the reference feeds of the FF4 inputs every epoch; seeds start at different draws
            draw = (epoch - 1 + seed - 1) % future_resample
            draw_file = f"future{FUTURE_VARIANT}" + (f"-r{draw}" if draw else "")  # not `name`: that is the run name
            train.data["future"] = future_draw(draw_file)
            click.echo(f"epoch {epoch}: FF4 inputs from {draw_file}.npy")
        total, count = torch.zeros((), device="cuda"), 0
        chunks = train.batches(allowed, tokens, max_feeds, True, generator, bucketed=graphs)
        if smoke:  # one batch per width bucket, widest first (every graph gets captured, the largest batches come early), then timed steps
            width_of = lambda chunk: bucket_of(int(train.sizes[chunk].max())) if graphs else int(train.sizes[chunk].max())
            first = {}
            for index, chunk in enumerate(chunks):
                first.setdefault(width_of(chunk), index)
            picked = [chunks[first[width]] for width in sorted(first, reverse=True)]
            chunks = picked + [chunks[index] for index in generator.choice(len(chunks), smoke, replace=False)]
            timed_from, smoke_profiler = len(picked), None
            click.echo(f"smoke: {len(picked)} width buckets, then {smoke} timed steps")
        val_slots = {}
        if val_fold >= 0 or pseudo:  # val batches spread at random over the train steps of the epoch
            for chunk, slot in zip(val.batches(val_train, tokens, max_feeds, True, generator), generator.integers(0, len(chunks), 10**6)):
                val_slots.setdefault(int(slot), []).append(chunk)
        unlabeled_slots, domain_slots = {}, {}
        for source, feeds in domain_sources:
            for chunk, slot in zip(source.batches(feeds, tokens, max_feeds, True, generator), generator.integers(0, len(chunks), 10**6)):
                domain_slots.setdefault(int(slot), []).append((source, chunk))
        for source, feeds in unlabeled:
            for chunk, slot in zip(source.batches(feeds, tokens, max_feeds, True, generator), generator.integers(0, len(chunks), 10**6)):
                unlabeled_slots.setdefault(int(slot), []).append((source, chunk))
        for step, batch in enumerate(train.stream(chunks) if not soup else ()):  # ES2: no training steps
            if smoke and step == timed_from:
                torch.cuda.synchronize()
                smoke_started = time.time()
                if profile:
                    smoke_profiler = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA])
                    smoke_profiler.__enter__()
            if future_hide and "future" in batch:  # F7m: these feeds look like the end of the split
                hidden = torch.rand(len(batch["future"]), device=batch["future"].device) < future_hide
                later = torch.zeros(batch["future"].shape[-1], dtype=torch.bool, device=hidden.device)
                later[[0, 1, 2, 6]] = True  # has a later show, f5 change and days to it, max f5 of the others
                batch = dict(batch)
                batch["future"] = batch["future"].masked_fill(hidden[:, None, None] & later, 0)
            if thin_candidates or hide_votes or hide_stats or thin_history:
                batch = augment(batch, thin_candidates, hide_votes, hide_stats, thin_history)
            full_width = batch["mask"].shape[1]
            if split_feeds or candidate_drop or history_shift or f_warp or vector_noise or block_drop or drop_event_kind or event_drop or history_crop:
                batch = augment_more(batch, split_feeds, history_shift, f_warp, vector_noise, block_drop, drop_event_kind, event_drop, history_crop)
            if near_duplicates:
                batch = dict(batch)
                batch["target"] = near_duplicate_targets(batch, near_duplicates)
            if stepper is not None:
                value = stepper(batch, full_width)
                for chunk in val_slots.get(step, ()):  # labeled val feeds: eager, into the same .grad tensors
                    labeled = val.finish(val.cut(chunk))
                    if split_val:  # PB1: labeled val feeds split into halves like the train feeds
                        labeled = augment_more(labeled, True, 0, 0, 0, 0, 0)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        val_logits = runner(labeled)
                    val_value = loss_function(loss, val_logits, labeled)
                    if teacher_val_weight:  # TV1
                        val_value = (1 - teacher_val_weight) * val_value + teacher_val_weight * teacher_loss(val_logits, labeled, teacher_temperature)
                    (val_value * (val_weight * len(chunk) / train_per_batch)).backward()
                for source, chunk in unlabeled_slots.get(step, ()):  # NU1 (30.11): next-event feeds without labels, eager as val
                    extra = next_batch(source.finish(source.cut(chunk)), 1.0, signature=next_signature, positives=next_positives, wide=next_wide)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        next_logits = runner(extra)
                    scale = next_weight * next_unlabeled_weight * len(chunk) / (train_per_batch * next_share)
                    (loss_function(loss, next_logits, extra, feed_weight=extra["weight"]) * scale).backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                if schedule.last_epoch < schedule.total_steps - 1:
                    schedule.step()
                total, count = total + value, count + 1
                if after_step():
                    stop_now = True
                    break
                continue
            feed_weight = None
            if recent_days:  # the last `recent_days` days of the training window weigh twice
                feed_weight = 1.0 + (batch["day"] > last_day - recent_days).float()
            if "feedw" in batch:  # RW1
                feed_weight = batch["feedw"] if feed_weight is None else feed_weight * batch["feedw"]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = runner(batch)
            if stop_weight:
                batch = apply_stop(batch, stop_weight)
            if later_positives:  # only the loss changes: the model still sees the whole feed
                hidden = batch["later_pos"].bool() & batch["mask"]
                batch = dict(batch)
                if later_positives == "drop":
                    batch["mask"] = batch["mask"] & ~hidden
                else:
                    batch["target"] = torch.where(hidden, torch.ones_like(batch["target"]), batch["target"])
            if asym_tables is not None and "pos" in batch:
                value = asym_position_loss(logits, batch, *asym_tables, feed_weight=feed_weight)
            else:
                value = loss_function(loss, logits, batch, click_weight, below_click_weight, shift_weight, loss_temperature, approx_weight, feed_weight, smoothing)
            if teacher and "teacher" in batch:  # KD1: (1 - w) x clicks + w x softmax(teacher) = a mix of the two cross-entropies
                value = (1 - teacher_weight) * value + teacher_weight * teacher_loss(logits, batch, teacher_temperature, feed_weight=feed_weight)
            if within_weight:
                value = value + within_weight * within_category_loss(logits, batch, feed_weight=feed_weight)
            if adjacent_weight and "pos" in batch:
                value = value + adjacent_weight * adjacent_pair_loss(logits, batch, adjacent_span, feed_weight=feed_weight)
            if deep_ndcg:
                value = value + deep_ndcg * deep_ndcg_loss(logits, batch, deep_from, feed_weight=feed_weight)
            if embed_main:
                value = value + embed_main * embedding_loss(logits, batch)
            if aux_position and "pos" in batch:
                value = value + aux_position * (listwise_depth_loss(model.predicted_depth, batch, AUX_TEMPERATURE) if aux_listwise else depth_loss(model.predicted_depth, batch))
            if dense_next and causal_layers:  # DNX1
                value = value + dense_next * model.dense_loss
            if member_weight:
                value = value + member_weight * member_loss(runner, batch)
            if prod_order and "pos" in batch:  # S4: among the non-clicked candidates, production's order is a soft target
                others = batch["mask"] & (batch["target"] <= 0)
                wanted = torch.softmax((-batch["pos"].float() / 10).masked_fill(~others, -1e4), dim=-1)
                predicted = torch.log_softmax(logits.float().masked_fill(~others, -1e4), dim=-1)
                usable = others.sum(-1) > 1
                value = value + prod_order * (-(wanted * predicted).masked_fill(~others, 0).sum(-1))[usable].mean()
            if domain_weight:  # N4: train feeds are domain 0
                value = value + domain_weight * F.binary_cross_entropy_with_logits(model.domain_logit, torch.zeros_like(model.domain_logit))
            optimizer.zero_grad(set_to_none=True)
            value.backward()
            for source, chunk in domain_slots.get(step, ()):  # N4: val and test feeds are domain 1; their logits are not used
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    runner(source.finish(source.cut(chunk)))
                (domain_weight * F.binary_cross_entropy_with_logits(model.domain_logit, torch.ones_like(model.domain_logit))).backward()
            if next_weight:
                extra = next_batch(batch, next_share, signature=next_signature, positives=next_positives, wide=next_wide)
                if extra is not None:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        next_logits = runner(extra)
                    next_value = next_weight * loss_function(loss, next_logits, extra, feed_weight=extra["weight"])
                    if embed_next:
                        next_value = next_value + next_weight * embed_next * embedding_loss(next_logits, extra, feed_weight=extra["weight"])
                    next_value.backward()
                    value = value + next_value.detach()
            if future_positives:
                extra = future_batch(batch, next_share)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    future_logits = runner(extra)
                (future_positives * loss_function(loss, future_logits, extra, feed_weight=extra["weight"])).backward()
            for source, chunk in unlabeled_slots.get(step, ()):
                extra = next_batch(source.finish(source.cut(chunk)), 1.0, signature=next_signature, positives=next_positives, wide=next_wide)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    next_logits = runner(extra)
                # The train next-event loss is a mean over ~train_per_batch * next_share feeds.
                scale = next_weight * next_unlabeled_weight * len(chunk) / (train_per_batch * next_share)
                (loss_function(loss, next_logits, extra, feed_weight=extra["weight"]) * scale).backward()
            for chunk in val_slots.get(step, ()):
                labeled = val.finish(val.cut(chunk))
                if split_val:  # PB1: labeled val feeds split into halves like the train feeds
                    labeled = augment_more(labeled, True, 0, 0, 0, 0, 0)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    val_logits = runner(labeled)
                # The train loss is a mean over ~train_per_batch feeds: a val feed weighs val_weight train feeds.
                val_value = loss_function(loss, val_logits, labeled)
                if teacher_val_weight:  # TV1
                    val_value = (1 - teacher_val_weight) * val_value + teacher_val_weight * teacher_loss(val_logits, labeled, teacher_temperature)
                val_value = val_value * (val_weight * len(chunk) / train_per_batch)
                val_value.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if schedule.last_epoch < schedule.total_steps - 1:  # the number of batches varies a little between shuffles
                schedule.step()
            if average is not None:
                average.update_parameters(model)
            total, count = total + value.detach(), count + 1  # no host sync inside the loop
            if after_step():
                stop_now = True
                break
        if smoke:
            torch.cuda.synchronize()
            step_seconds = (time.time() - smoke_started) / smoke
            if smoke_profiler is not None:
                smoke_profiler.__exit__(None, None, None)
                click.echo(smoke_profiler.key_averages().table(sort_by="cuda_time_total", row_limit=35, max_name_column_width=60))
        if epoch_mean is not None and epoch > epochs - epoch_average and not smoke:
            epoch_mean.update_parameters(model)
        final = model if average is None else average.module
        stop_now = stop_now or bool(soup)
        history.append({"epoch": epoch, "train_loss": total.item() / max(count, 1), "seconds": round(time.time() - fit_started)})
        if epoch % val_every == 0 or epoch == epochs or smoke or stop_now:  # SP13: val is predicted every --val-every epochs and always after the last
            scored = keys.with_columns(pl.Series("score", predict(final, val, predict_tokens)))
            if stepper is not None:  # the eager prediction's cached blocks are not needed by the graphs
                torch.cuda.empty_cache()
            ndcg = validation.scored_ndcg(scored.with_columns(target) if measured is None else scored.with_columns(target).join(measured, on="feed_id", how="semi"))
            history[-1].update(val_ndcg=ndcg, seconds=round(time.time() - fit_started))
        if stepper is not None:
            history[-1].update(graphs=len(stepper.graphs), reserved_gb=round(torch.cuda.memory_reserved() / 2**30, 2), peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
        if average is not None:
            raw = keys.with_columns(pl.Series("score", predict(model, val, tokens)))
            history[-1]["val_ndcg_raw"] = validation.scored_ndcg(raw.with_columns(target))
        click.echo(json.dumps(history[-1]))
        if smoke:
            used = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split(",")
            batches_per_epoch = len(train.batches(allowed, tokens, max_feeds, True, np.random.default_rng(0)))
            click.echo("SMOKE " + json.dumps({"step_seconds": round(step_seconds, 4), "epoch_estimate_seconds": round(step_seconds * batches_per_epoch), "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                                              "reserved_gb": round(torch.cuda.memory_reserved() / 2**30, 2), "card_used_gb": round(float(used[0]) / 1024, 2), "card_total_gb": round(float(used[1]) / 1024, 2),
                                              "graphs": len(stepper.graphs) if stepper is not None else 0, "rss_gb": round(int(open("/proc/self/status").read().split("VmRSS:")[1].split()[0]) / 2**20, 2)}))
            return
        if stop_now:  # ES1: the last trunk checkpoint or the end of the branch decay
            history[-1]["stopped_at_step"] = global_step
            break
    gpu = meter.stop()
    if stepper is not None:  # the graphs are not needed any more; their pool did not come back to the card in practice (PL7 and
        stepper.graphs.clear()  # EM1a paged at home on full batches after this), so the held-out days keep a quarter of the tokens
        stepper.pool = None
        stepper = None
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    output.mkdir(parents=True)
    scored.write_parquet(output / "val.parquet")
    if average is not None:
        raw.write_parquet(output / "val-raw.parquet")
    if epoch_mean is not None:
        swa_scored = keys.with_columns(pl.Series("score", predict(epoch_mean.module, val, predict_tokens)))
        swa_scored.write_parquet(output / "val-swa.parquet")
        history[-1]["val_ndcg_swa"] = validation.scored_ndcg(swa_scored.with_columns(target) if measured is None else swa_scored.with_columns(target).join(measured, on="feed_id", how="semi"))
        click.echo(f"{name}: val NDCG of the mean of the last {epoch_average} epochs {history[-1]['val_ndcg_swa']:.5f} (normal weights {ndcg:.5f})")
    torch.save({"state_dict": final.state_dict(), "config": config}, output / "model.pt")
    if epoch_mean is not None:
        torch.save({"state_dict": epoch_mean.module.state_dict(), "config": config}, output / "model-swa.pt")
    if mode == "stale":  # the held-out train days (holdout.py) in this process: the cache and the model are already loaded
        import holdout
        if future_resample:  # the held-out days get the reference draw holdout.py would load
            train.data["future"] = future_draw(f"future{FUTURE_VARIANT}")
        held, _ = holdout.held_out_table(final, train, predict_tokens)
        held.write_parquet(output / "holdout.parquet")
        click.echo(f"{name}: held-out train days, {held.height} feeds, NDCG {held['ndcg'].mean():.5f}")
        for extra_name, extra_model in (("raw", model if average is not None else None), ("swa", epoch_mean.module if epoch_mean is not None else None)):
            if extra_model is not None:  # SE4: the held-out days for the other weights of the same run
                extra_held, _ = holdout.held_out_table(extra_model, train, predict_tokens)
                extra_held.write_parquet(output / f"holdout-{extra_name}.parquet")
                click.echo(f"{name}: held-out train days ({extra_name} weights), NDCG {extra_held['ndcg'].mean():.5f}")
    if oof_fold >= 0:  # AG22n: out-of-fold scores of every train feed of this fold (all days)
        feeds = np.flatnonzero(fold_of_feed == oof_fold)
        final.eval()
        scores = torch.zeros(len(train.item_id), device="cuda")
        with torch.inference_mode():
            for batch in train.stream(train.batches(feeds, predict_tokens, 1024, shuffle=False)):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = final(batch)
                scores[batch["rows"][batch["mask"]]] = logits.float()[batch["mask"]]
        rows = np.flatnonzero(np.repeat(fold_of_feed == oof_fold, train.sizes))
        np.save(output / "oof-rows.npy", rows)
        np.save(output / "oof-scores.npy", scores.cpu().numpy()[rows])
        click.echo(f"{name}: out-of-fold scores of {len(feeds)} train feeds of fold {oof_fold}")
    if position_tower:
        config["position_bias"] = [round(value, 3) for value in model.position.weight.squeeze(-1).tolist()]
    if end_bias:
        config["end_bias_values"] = [round(value, 3) for value in model.end.weight.squeeze(-1).tolist()]
    if test:
        del train
        torch.cuda.empty_cache()
        tested = Split("test", prepare("test", None), cached_summary=cached("test"), item_stats=item_stats, mask_missing=mask_missing, collab=collab, item_memory=bool(item_memory), neighbours=neighbour_items, clusters=clusters, future=future, future_extra=future_extra)
        submission = pl.DataFrame({"feed_id": np.repeat(tested.feed_id, tested.sizes), "item_id": tested.item_id, "score": predict(final, tested, tokens).astype(np.float32)})
        submission.write_parquet(output / "submission.parquet", compression="zstd")
        if epoch_mean is not None:  # review 28.11: --epoch-average also gives its test file and weights (it used to reach val and the held-out days only)
            pl.DataFrame({"feed_id": np.repeat(tested.feed_id, tested.sizes), "item_id": tested.item_id, "score": predict(epoch_mean.module, tested, tokens).astype(np.float32)}).write_parquet(output / "submission-swa.parquet", compression="zstd")
    report = {**config, "train_feeds": len(allowed), "fit_seconds": round(time.time() - fit_started), "val_ndcg": ndcg, "history": history, "pretrain": pretrain_report,
              "parameters": sum(parameter.numel() for parameter in model.parameters()), **gpu}
    repro.write(output, captured, val_ndcg=ndcg)
    (output / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    click.echo(f"{name}: val NDCG {ndcg:.5f}, fit {report['fit_seconds']}s, GPU {gpu['gpu_utilization_mean']:.0f}%, {gpu['gpu_memory_max_mib'] / 1024:.1f} GB, {gpu['gpu_power_mean_w']:.0f} W -> {output}")


if __name__ == "__main__":
    main()
