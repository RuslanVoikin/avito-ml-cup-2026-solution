"""Plan EN: neighbours by embeddings.

    python embedding_neighbours.py users --target val --target test --target train:M   # EN1
    python embedding_neighbours.py items --target val --target test --target train:M   # EN2

EN1 (users): the K train feeds nearest to the feed by the cosine of the user embedding are its neighbours; leak rules of
collab.py - not a feed of the same known user, at least LAG days older (val `-stale`: up to 14.09). Their history items,
weighted by the cosine and by rarity, without the feed's own history and items without a train vector, are written in
the format of neighbour_items.py under the prefix embn (read with --neighbour-items --neighbour-source embn).

EN2 (items): for every candidate the K train items nearest to it by the item vector (items with MIN_SHOWS+ shows in
train, the item itself left out). Their shows, clicks and the clicks expected from the production positions are summed
over the train days up to (feed day - LAG), weighted by the cosine: itemnb.npy, float16 [candidates, 4] = log1p of
the shows and the clicks of the similar items, log of clicks over expected clicks, the mean cosine of the K nearest.
Val also gets itemnb-stale.npy (days up to 14.09).

EN3 (20.11, AGD1: the network loses most inside a category): EN2_SAME_CATEGORY=1 takes the neighbours only from the
candidate's own category, EN2_K sets K; with EN2_OUTPUT=itemnb3 EN2_K=20 EN2_SAME_CATEGORY=1 -> itemnb3.npy, same columns.
S5 (20.11): EN2_STRONG=1 writes 2 other columns for the same neighbours: log1p of their strong history events (type != 1,
occurrences in train histories by the day of the feed) and log((strong + 0.05) / (shows + 0.05)) - a conversion
proxy for cold items.
A6-lite (22.11): EN2_RAW=1 writes the K neighbours one by one instead of the weighted sums, sorted by cosine:
[candidates, 3K] = per neighbour its cosine, log1p of its shows, log of its clicks over expected (0 when none).
EN5 (20.11): EN2_WINDOW=3 sums only the last 3 train days up to (feed day - LAG): the recent trend of the niche.
EN7 (20.11, S1 + S2): EN2_CONTEXT=1 writes 9 other columns: shows, clicks, log clicks / expected of the K neighbours (a)
to recipients whose feed history has the item's category and (b) to the others (6); the cosine-weighted mean production
percentile of the neighbours' positions (1 = top), the item's own mean percentile and whether it has own shows (3).
"""

import multiprocessing
import os
import time

import click
import numpy as np
import polars as pl
import scipy.sparse as sp
import torch
import torch.nn.functional as F

import collab
import feed_neighbours
import features
import item_stats
import neighbour_items
import train_nn

K, MIN_SHOWS = int(os.environ.get("EN2_K", 50)), int(os.environ.get("EN2_MIN_SHOWS", 20))  # EN9: EN2_MIN_SHOWS=5 - closer neighbours
SAME_CATEGORY = os.environ.get("EN2_SAME_CATEGORY", "0") == "1"
CONTEXT = os.environ.get("EN2_CONTEXT", "0") == "1"
STRONG = os.environ.get("EN2_STRONG", "0") == "1"  # S5: strong history events of the neighbours, 2 columns  # EN7: recipient context and production percentile, 9 columns
RESIDUAL = os.environ.get("EN2_RESIDUAL", "0") == "1"  # AG22n (22.11): out-of-fold residuals of the network (train-M/pfresid.npy, ag22.py) instead of shows and clicks
IDS = os.environ.get("EN2_IDS", "0") == "1"  # NB8 (23.11): also write the K neighbours' item ids and cosines (<output>_ids.npy int32, <output>_cos.npy float16; -1 / 0 = none)
RAW = os.environ.get("EN2_RAW", "0") == "1"  # A6-lite (22.11): every neighbour on its own, 3 columns each (cosine, log shows, log clicks / expected)
WINDOW = int(os.environ.get("EN2_WINDOW", 0))  # EN5: only the last WINDOW train days up to (feed day - LAG); 0 = all days
CHUNK_ITEMS = int(os.environ.get("EN2_CHUNK", 4_000_000))  # distinct candidate items per chunk in EN2 (items)
OUTPUT = os.environ.get("EN2_OUTPUT", "itemnb")  # a check writes elsewhere
ROWS = int(os.environ.get("EN2_ROWS", 1_000_000))  # candidate rows per GPU block; ENR with K=256 needs ~200k (1M rows x 256 neighbours x several float32 copies failed on 16 GB, 28.11)
RADIUS = [float(x) for x in os.environ.get("EN2_RADIUS", "").split(",") if x]  # ENR (28.11, user's idea): neighbours by distance, not by count - per cosine threshold t: log1p(number of the K nearest with cosine >= t), log1p shows, log1p clicks, log clicks / expected of those
SHARED = {}


def origin_day() -> int:
    return int(item_stats.day_of(np.load(train_nn.cache_folder("train", "M") / "timestamp.npy")).min())


def users_of(split: str, size: str | None) -> np.ndarray:
    return pl.concat([pl.read_parquet(part, columns=["user_id"]) for part in features.parts(split, size)])["user_id"].to_numpy()


def nearest(queries: torch.Tensor, reference: torch.Tensor, count: int, chunk: int = 1024, block: int = 500_000, query_category=None, reference_category=None):
    """Top `count` cosines of every query among the reference rows (both normalized, on the GPU); with categories (GPU
    tensors) only reference rows of the query's category count."""
    values, indices = [], []
    for start in range(0, len(queries), chunk):
        query = queries[start : start + chunk]
        own_category = query_category[start : start + chunk, None] if query_category is not None else None
        best_value = torch.full((len(query), count), -2.0, device=query.device)
        best_index = torch.zeros((len(query), count), dtype=torch.long, device=query.device)
        for first in range(0, len(reference), block):
            scores = query @ reference[first : first + block].T  # half: a float copy of [chunk, block] would double the memory
            if own_category is not None:
                scores = scores.masked_fill(own_category != reference_category[None, first : first + block], -2.0)
            value, index = scores.topk(min(count, scores.shape[1]), dim=1)
            merged_value, order = torch.cat([best_value, value.float()], 1).topk(count, dim=1)
            best_index = torch.cat([best_index, index + first], 1).gather(1, order)
            best_value = merged_value
        values.append(best_value.cpu())
        indices.append(best_index.cpu())
    return torch.cat(values).numpy(), torch.cat(indices).numpy()


def items_work(bounds):
    first, last = bounds
    return first, *feed_neighbours.top_items(SHARED["neighbours"][first:last], SHARED["own"][first:last], SHARED["voter_history"], SHARED["usable"])


@click.group()
def main():
    pass


@main.command()
@click.option("--target", multiple=True, required=True)
@click.option("--workers", default=8)
def users(target, workers):
    """EN1: the history items of the users nearest by the embedding."""
    started = time.time()
    origin = origin_day()
    voters = train_nn.cache_folder("train", "L")
    voter_vectors = F.normalize(torch.from_numpy(np.load(voters / "user.npy")).cuda().float(), dim=1).half()  # int8 squares overflow float16
    voter_day = item_stats.day_of(np.load(voters / "timestamp.npy")) - origin
    voter_user = users_of("train", "L")
    hrows, hitems = collab.histories("train", "L")[:2]
    unique = np.unique(hitems[hitems < collab.ITEMS])
    column_of = np.full(collab.ITEMS, -1, dtype=np.int32)
    column_of[unique] = np.arange(len(unique), dtype=np.int32)
    history = collab.matrix(hrows, column_of[np.minimum(hitems, collab.ITEMS - 1)], len(voter_user), len(unique)).tocsr()
    popularity = np.asarray(history.sum(0)).ravel()
    vectors = neighbour_items.vector_rows()
    SHARED.update(voter_history=history, usable=((1 / np.sqrt(np.maximum(popularity, 1))) * (vectors[unique] >= 0)).astype(np.float32))
    del hrows, hitems
    click.echo(f"voters: {len(voter_user)} train feeds, {len(unique)} history items, {time.time() - started:.0f}s")
    for name in target:
        split, size = (name.split(":") + [None])[:2]
        folder = train_nn.cache_folder(split, size)
        query = F.normalize(torch.from_numpy(np.load(folder / "user.npy")).cuda().float(), dim=1).half()
        day = item_stats.day_of(np.load(folder / "timestamp.npy")) - origin
        user = users_of(split, size)
        trows, titems = collab.histories(split, size)[:2]
        known = (titems < collab.ITEMS) & (column_of[np.minimum(titems, collab.ITEMS - 1)] >= 0)
        own = collab.matrix(trows[known], column_of[titems[known]], len(user), len(unique)).tocsr()
        versions = [("", collab.ITEMS), ("-stale", collab.STALE_DAY)] if split == "val" else [("", collab.ITEMS)]
        for suffix, last_day in versions:
            rows, cols, vals = [], [], []
            for target_day in np.unique(day):
                feeds = np.flatnonzero(day == target_day)
                allowed = np.flatnonzero((voter_day <= target_day - collab.LAG) & (voter_day <= last_day))
                if not len(allowed):
                    continue
                value, index = nearest(query[feeds], voter_vectors[allowed], K + 16)
                index = allowed[index]
                same = (user[feeds][:, None] != 0) & (voter_user[index] == user[feeds][:, None])
                value = np.where(same, -2, value)
                order = np.argsort(-value, axis=1)[:, :K]
                value, index = np.take_along_axis(value, order, 1), np.take_along_axis(index, order, 1)
                good = value > 0
                rows.append(np.repeat(feeds, K)[good.ravel()])
                cols.append(index.ravel()[good.ravel()])
                vals.append(value.ravel()[good.ravel()].astype(np.float32))
            neighbours = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(user), len(voter_user)))
            SHARED.update(neighbours=neighbours, own=own)
            items = np.full((len(user), feed_neighbours.ITEMS), -1, dtype=np.int32)
            scores = np.zeros((len(user), feed_neighbours.ITEMS, 2), dtype=np.float32)
            bounds = [(first, min(first + 1000, len(user))) for first in range(0, len(user), 1000)]
            with multiprocessing.get_context("fork").Pool(workers) as pool:
                for first, part_items, part_scores in pool.imap_unordered(items_work, bounds):
                    items[first : first + len(part_items)], scores[first : first + len(part_items)] = part_items, part_scores
            feed_neighbours.save_items(folder, suffix, items, scores, unique, vectors, split != "train", prefix="embn")
            click.echo(f"{name}{suffix}: neighbours per feed {neighbours.nnz / len(user):.1f}, mean cosine {neighbours.data.mean():.3f}, "
                       f"feeds with items {np.mean(items[:, 0] >= 0):.1%}, {time.time() - started:.0f}s")


@main.command()
@click.option("--target", multiple=True, required=True)
@click.option("--name", default="uservotes")
def uservotes(target, name):
    """NB6e (22.11): skip and click votes of the K train feeds nearest by the user embedding (EN1 neighbours, lag LAG,
    not the same known user), weighted by the cosine: [candidates, 3] = log1p(1000 skip votes), log1p(1000 click votes),
    log((clicks + 0.05) / (shows + 0.05)). Collab voters need shared history items (83% of the candidates get none);
    every user has an embedding. Val also gets <name>-stale.npy (voters up to 14.09)."""
    started = time.time()
    origin = origin_day()
    parts = features.parts("train", "L")
    frames = [pl.read_parquet(part, columns=["user_embedding", "timestamp", "user_id"]) for part in parts]
    voter_vectors = F.normalize(torch.from_numpy(np.concatenate([f["user_embedding"].explode().to_numpy().reshape(len(f), -1) for f in frames])).cuda().float(), dim=1).half()
    voter_day = item_stats.day_of(np.concatenate([f["timestamp"].to_numpy() for f in frames])) - origin
    voter_user = np.concatenate([f["user_id"].to_numpy() for f in frames])
    del frames
    srows, sitems = collab.skipped("train", "L")[:2]
    crows, citems = collab.skipped("train", "L", clicks=True)[:2]
    unique = np.unique(np.concatenate([sitems, citems]))
    shows = sp.csr_matrix((np.ones(len(srows) + len(crows), np.float32), (np.concatenate([srows, crows]), np.searchsorted(unique, np.concatenate([sitems, citems])))), shape=(len(voter_user), len(unique)))
    clicks = sp.csr_matrix((np.ones(len(crows), np.float32), (crows, np.searchsorted(unique, citems))), shape=(len(voter_user), len(unique)))
    del srows, sitems, crows, citems
    click.echo(f"voters: {len(voter_user)} train L feeds, {shows.nnz} shows, {clicks.nnz} clicks, {len(unique)} items; {time.time() - started:.0f}s")
    for t in target:
        split, size = (t.split(":") + [None])[:2]
        folder = train_nn.cache_folder(split, size)
        query = F.normalize(torch.from_numpy(np.load(folder / "user.npy")).cuda().float(), dim=1).half()
        day = item_stats.day_of(np.load(folder / "timestamp.npy")) - origin
        user = users_of(split, size)[: len(day)]
        offsets = np.load(folder / "offsets.npy")
        item = np.load(folder / "item_id.npy").astype(np.int64)
        column = np.searchsorted(unique, item)
        known = (column < len(unique)) & (unique[np.minimum(column, len(unique) - 1)] == item)
        feed_of = np.repeat(np.arange(len(day)), np.diff(offsets))
        versions = [("", collab.ITEMS), ("-stale", collab.STALE_DAY)] if split == "val" else [("", collab.ITEMS)]
        for suffix, last_day in versions:
            rows, cols, vals = [], [], []
            for target_day in np.unique(day):
                feeds = np.flatnonzero(day == target_day)
                allowed = np.flatnonzero((voter_day <= target_day - collab.LAG) & (voter_day <= last_day))
                if not len(allowed):
                    continue
                value, index = nearest(query[feeds], voter_vectors[allowed], K + 16)
                index = allowed[index]
                same = (user[feeds][:, None] != 0) & (voter_user[index] == user[feeds][:, None])
                value = np.where(same, -2, value)
                order = np.argsort(-value, axis=1)[:, :K]
                value, index = np.take_along_axis(value, order, 1), np.take_along_axis(index, order, 1)
                good = value > 0
                rows.append(np.repeat(feeds, K)[good.ravel()])
                cols.append(index.ravel()[good.ravel()])
                vals.append(value.ravel()[good.ravel()].astype(np.float32))
            neighbours = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(day), len(voter_user)))
            out = np.zeros((len(item), 3), dtype=np.float16)
            for first in range(0, len(day), 2000):
                last = min(first + 2000, len(day))
                lo, hi = offsets[first], offsets[last]
                w = neighbours[first:last]
                ok = known[lo:hi]
                r, c = feed_of[lo:hi][ok] - first, column[lo:hi][ok]
                s_votes = np.asarray((w @ shows).tocsr()[r, c]).ravel()
                c_votes = np.asarray((w @ clicks).tocsr()[r, c]).ravel()
                block = np.zeros((hi - lo, 3), dtype=np.float32)
                block[ok] = np.stack([np.log1p(1000 * (s_votes - c_votes)), np.log1p(1000 * c_votes), np.log((c_votes + 0.05) / (s_votes + 0.05))], axis=1)
                block[~ok, 2] = np.log(0.05 / 0.05)
                out[lo:hi] = block
            temporary = folder / f"{name}{suffix}.partial"
            with open(temporary, "wb") as file:
                np.save(file, out)
            temporary.replace(folder / f"{name}{suffix}.npy")
            v = out.astype(np.float64)
            click.echo(f"{t}{suffix}: neighbours per feed {neighbours.nnz / len(day):.1f}, with skip votes {np.mean(v[:, 0] > 0):.1%}, with click votes {np.mean(v[:, 1] > 0):.1%}; {time.time() - started:.0f}s")


def candidate_vectors(split: str, size: str | None, rows: np.ndarray) -> np.ndarray:
    """Item vectors (int8) of the given candidate rows of a cache folder; zeros where there is no vector."""
    folder = train_nn.cache_folder(split, size)
    item = np.load(folder / "item.npy", mmap_mode="r")[rows]
    if (folder / "table.npy").exists():
        return np.load(folder / "table.npy")[item]
    embeddings = features.item_embeddings("train")
    index = item.astype(np.int64) - 1
    order = np.argsort(index)
    out = np.zeros((len(item), embeddings.shape[1]), dtype=np.int8)
    for start in range(0, len(order), 2_000_000):
        chunk = order[start : start + 2_000_000]
        out[chunk] = embeddings[np.maximum(index[chunk], 0)]  # sorted reads of the memmap
    out[index < 0] = 0
    return out


def context_flags(total: int) -> np.ndarray:
    """EN7: for every train L candidate (order of feed_neighbours.candidates) whether its category occurs in the feed's history."""
    flags, count = [], 0
    for part_file in features.parts("train", "L"):
        frame = pl.read_parquet(part_file, columns=["category_id", "history__category_id"])
        history = frame.with_row_index("row").explode("history__category_id").drop_nulls("history__category_id")
        mask = np.zeros((frame.height, 256), dtype=bool)
        mask[history["row"].to_numpy(), history["history__category_id"].to_numpy().astype(np.int64) + 128] = True
        sizes = frame["category_id"].list.len().to_numpy()
        category = frame["category_id"].explode().to_numpy().astype(np.int64)
        flags.append(mask[np.repeat(np.arange(frame.height), sizes), category + 128] & (category != 0))
        count += int(sizes.sum())
    out = np.concatenate(flags)
    assert len(out) == total == count, (len(out), total)
    return out


@main.command()
@click.option("--target", multiple=True, required=True)
def items(target):
    """EN2: how the items nearest to the candidate by the vector did in train, up to the feed's day minus LAG."""
    started = time.time()
    origin = origin_day()
    rows, cand, positions, clicks, _, stamps = feed_neighbours.candidates("train", "L")
    day = (item_stats.day_of(stamps) - origin)[rows]
    days = int(day.max()) + 1
    rate = np.bincount(np.minimum(positions, 400), weights=clicks, minlength=401) / np.maximum(np.bincount(np.minimum(positions, 400), minlength=401), 1)
    shows = np.bincount(cand, minlength=collab.ITEMS)
    vectors = neighbour_items.vector_rows()
    reference = np.flatnonzero((shows >= MIN_SHOWS) & (vectors >= 0))
    slot = np.full(collab.ITEMS, -1, dtype=np.int32)
    slot[reference] = np.arange(len(reference), dtype=np.int32)
    inside = slot[cand] >= 0
    key = slot[cand[inside]].astype(np.int64) * days + day[inside]
    size = len(reference) * days
    columns = [np.ones(int(inside.sum()), np.float32), clicks[inside].astype(np.float32), rate[np.minimum(positions[inside], 400)].astype(np.float32)]
    if RESIDUAL:  # AG22n: train M is the prefix of train L in cache order; only its shows have out-of-fold residuals
        residual = np.load(train_nn.cache_folder("train", "M") / "pfresid.npy")
        counted, value = np.zeros(len(cand), np.float32), np.zeros(len(cand), np.float32)
        counted[: len(residual)], value[: len(residual)] = 1, residual
        columns = [counted[inside], value[inside]]
        click.echo(f"AG22n: {len(residual)} train M shows with residuals, mean {residual.mean():+.4f}, mean abs {np.abs(residual).mean():.4f}")
    if CONTEXT:
        flag = context_flags(len(cand))[inside].astype(np.float32)
        feed_size = np.bincount(rows)
        percentile = (1 - positions / np.maximum(feed_size[rows] - 1, 1))[inside].astype(np.float32)
        click.echo(f"EN7: category in the recipient's history for {flag.mean():.1%} of the shows")
        columns += [column * flag for column in columns] + [percentile]
    per_day = [np.bincount(key, weights=weights, minlength=size).reshape(len(reference), days).astype(np.float32) for weights in columns]
    del columns
    if STRONG:  # S5: strong events (type != 1) with the reference items in train histories, by the day of the feed
        strong = np.zeros(size, dtype=np.float64)
        for part_file in features.parts("train", "L"):
            frame = pl.read_parquet(part_file, columns=["timestamp", "history__item_id", "history__event_type"])
            event_day = np.repeat(item_stats.day_of(frame["timestamp"].to_numpy()) - origin, frame["history__item_id"].list.len().to_numpy())
            event_item = frame["history__item_id"].explode().drop_nulls().to_numpy().astype(np.int64)
            event_type = frame["history__event_type"].explode().drop_nulls().to_numpy()
            keep = (event_type != 1) & (event_item < collab.ITEMS) & (event_day >= 0) & (event_day < days)
            event_slot = slot[np.minimum(event_item[keep], collab.ITEMS - 1)]
            ok = event_slot >= 0
            strong += np.bincount(event_slot[ok].astype(np.int64) * days + event_day[keep][ok], minlength=size)
        per_day.append(strong.reshape(len(reference), days).astype(np.float32))
        click.echo(f"S5: strong events of reference items {strong.sum():.0f}")
        del strong
    del rows, cand, positions, clicks, stamps, day, key
    cumulative = [torch.from_numpy(np.cumsum(array, axis=1)).cuda() for array in per_day]  # [reference, days]: through the day
    embeddings = features.item_embeddings("train")
    table = torch.zeros((len(reference), embeddings.shape[1]), dtype=torch.float16)
    for start in range(0, len(reference), 1_000_000):
        rows_ref = vectors[reference[start : start + 1_000_000]]
        order = np.argsort(rows_ref)
        block = np.zeros((len(rows_ref), embeddings.shape[1]), dtype=np.int8)
        block[order] = embeddings[rows_ref[order]]
        table[start : start + 1_000_000] = torch.from_numpy(block.astype(np.float16))
    table = F.normalize(table.cuda().float(), dim=1).half()
    reference_category = None
    if SAME_CATEGORY:
        item_category = np.full(collab.ITEMS, -999, dtype=np.int16)
        for part_file in features.parts("train", "L"):
            frame = pl.read_parquet(part_file, columns=["item_id", "category_id"]).select(pl.col("item_id").explode(), pl.col("category_id").explode()).filter(pl.col("item_id") < collab.ITEMS)
            item_category[frame["item_id"].to_numpy()] = frame["category_id"].to_numpy()
        reference_category = torch.from_numpy(item_category[reference].astype(np.int64)).cuda()
    click.echo(f"reference: {len(reference)} items with {MIN_SHOWS}+ shows and a vector, {days} days, {time.time() - started:.0f}s")
    for name in target:
        split, size = (name.split(":") + [None])[:2]
        folder = train_nn.cache_folder(split, size)
        item_id = np.load(folder / "item_id.npy").astype(np.int64)
        offsets = np.load(folder / "offsets.npy")
        feed_day = item_stats.day_of(np.load(folder / "timestamp.npy")) - origin
        row_day = np.repeat(feed_day, np.diff(offsets))
        unique, first_row, inverse = np.unique(item_id, return_index=True, return_inverse=True)
        inverse = inverse.astype(np.int32)
        del item_id
        # Chunks of the distinct items (train L has tens of millions: their vectors and 51 neighbours each did not fit in RAM):
        # neighbours of a chunk, then at once the output rows of the candidates with those items.
        by_item = np.argsort(inverse, kind="stable")
        bounds = np.searchsorted(inverse[by_item], np.arange(0, len(unique) + CHUNK_ITEMS, CHUNK_ITEMS))
        versions = [("", days - 1), ("-stale", collab.STALE_DAY)] if split == "val" else [("", days - 1)]
        outs = {suffix: np.zeros((len(inverse), 4 * len(RADIUS) if RADIUS else 3 * K if RAW else 9 if CONTEXT else 2 if (STRONG or RESIDUAL) else 4), dtype=np.float16) for suffix, _ in versions}
        has = np.zeros(len(inverse), dtype=bool)
        if IDS:
            ids_out, cos_out = np.full((len(inverse), K), -1, dtype=np.int32), np.zeros((len(inverse), K), dtype=np.float16)
        for part, first in enumerate(range(0, len(unique), CHUNK_ITEMS)):
            last = min(first + CHUNK_ITEMS, len(unique))
            raw = candidate_vectors(split, size, first_row[first:last])
            has_item = np.abs(raw.astype(np.int16)).sum(1) > 0
            query = F.normalize(torch.from_numpy(raw.astype(np.float16)).cuda().float(), dim=1).half()
            del raw
            query_category = torch.from_numpy(np.load(folder / "category.npy", mmap_mode="r")[first_row[first:last]].astype(np.int64)).cuda() if SAME_CATEGORY else None
            value, index = nearest(query, table, K + 1, query_category=query_category, reference_category=reference_category)
            del query
            own = slot[np.minimum(unique[first:last], collab.ITEMS - 1)][:, None] == index  # the item itself is not its own neighbour
            value = np.where(own, -2, value)
            order = np.argsort(-value, axis=1)[:, :K]
            value, index = np.take_along_axis(value, order, 1), np.take_along_axis(index, order, 1)
            weight = torch.from_numpy(np.clip(value, 0, None)).cuda()  # -2 (no neighbour of the category) gives weight 0
            index_gpu = torch.from_numpy(index).cuda()
            rows_all = by_item[bounds[part] : bounds[part + 1]]
            own_slot = torch.from_numpy(slot[np.minimum(unique[first:last], collab.ITEMS - 1)].astype(np.int64)).cuda()  # EN7: the item's own row (-1: not a reference item)
            has[rows_all] = has_item[inverse[rows_all] - first]
            if IDS:
                local = inverse[rows_all] - first
                ids_out[rows_all] = np.where(value[local] > 0, reference[index[local]], -1).astype(np.int32)
                cos_out[rows_all] = np.clip(value[local], 0, None).astype(np.float16)
            for suffix, last_day in versions:
                through_all = np.clip(np.minimum(row_day[rows_all] - collab.LAG, last_day), -1, days - 1)
                for start in range(0, len(rows_all), ROWS):
                    rows_q = torch.from_numpy((inverse[rows_all[start : start + ROWS]] - first).astype(np.int64)).cuda()
                    upto = torch.from_numpy(through_all[start : start + ROWS]).cuda().long()
                    w, nb = weight[rows_q], index_gpu[rows_q]
                    if RAW:  # A6-lite: no sums, the K neighbours sorted by cosine side by side
                        each = [array[nb, upto.clamp_min(0)[:, None].expand_as(nb)] * (upto >= 0)[:, None] for array in cumulative[:3]]
                        valid = (w > 0).float()
                        block = torch.stack([w, torch.log1p(each[0]) * valid, torch.log((each[1] + 0.05) / (each[2] + 0.05)) * valid * (each[0] > 0)], dim=2).reshape(len(w), -1)
                        outs[suffix][rows_all[start : start + ROWS]] = block.cpu().numpy().astype(np.float16)
                        continue
                    if RADIUS:  # ENR: the neighbours inside each cosine radius (the count saturates at K)
                        each = [array[nb, upto.clamp_min(0)[:, None].expand_as(nb)] * (upto >= 0)[:, None] for array in cumulative[:3]]
                        parts = []
                        for t in RADIUS:
                            inside_t = (w >= t).float()
                            shown_t, clicked_t, expected_t = [(w * inside_t * g).sum(1) for g in each]
                            parts += [torch.log1p(inside_t.sum(1)), torch.log1p(shown_t), torch.log1p(clicked_t), torch.log((clicked_t + 0.05) / (expected_t + 0.05)) * (shown_t > 0)]
                        outs[suffix][rows_all[start : start + ROWS]] = torch.stack(parts, dim=1).cpu().numpy().astype(np.float16)
                        continue
                    sums = []
                    for array in cumulative:
                        gathered = array[nb, upto.clamp_min(0)[:, None].expand_as(nb)] * (upto >= 0)[:, None]
                        if WINDOW:  # minus the cumulative sums through day upto - WINDOW
                            before = upto - WINDOW
                            gathered = gathered - array[nb, before.clamp_min(0)[:, None].expand_as(nb)] * (before >= 0)[:, None]
                        sums.append((w * gathered).sum(1))
                    ratio = lambda c, e: torch.log((c + 0.05) / (e + 0.05))
                    if CONTEXT:
                        shown, clicked, expected, shown_c, clicked_c, expected_c, percentile_sum = sums
                        own = own_slot[rows_q]
                        known = (own >= 0) & (upto >= 0)
                        own_shows = cumulative[0][own.clamp_min(0), upto.clamp_min(0)] * known
                        own_percentile = cumulative[6][own.clamp_min(0), upto.clamp_min(0)] * known
                        block = torch.stack([torch.log1p(shown_c), torch.log1p(clicked_c), ratio(clicked_c, expected_c),
                                             torch.log1p(shown - shown_c), torch.log1p(clicked - clicked_c), ratio(clicked - clicked_c, expected - expected_c),
                                             percentile_sum / shown.clamp_min(1e-3) * (shown > 0), own_percentile / own_shows.clamp_min(1e-3) * (own_shows > 0), (own_shows > 0).float()], dim=1)
                    elif RESIDUAL:
                        shown, residual_sum = sums
                        block = torch.stack([torch.log1p(shown), residual_sum / shown.clamp_min(1e-3) * (shown > 0)], dim=1)
                    elif STRONG:
                        shown, clicked, expected, strong_sum = sums
                        block = torch.stack([torch.log1p(strong_sum), ratio(strong_sum, shown)], dim=1)
                    else:
                        shown, clicked, expected = sums
                        block = torch.stack([torch.log1p(shown), torch.log1p(clicked), ratio(clicked, expected), w.mean(1)], dim=1)
                    outs[suffix][rows_all[start : start + ROWS]] = block.cpu().numpy().astype(np.float16)
            del weight, index_gpu, value, index, own_slot
            click.echo(f"  {name}: items {last}/{len(unique)}, {time.time() - started:.0f}s")
        if IDS:
            ids_out[~has], cos_out[~has] = -1, 0
            for array, kind in ((ids_out, "ids"), (cos_out, "cos")):
                with open(folder / f"{OUTPUT}_{kind}.partial", "wb") as file:
                    np.save(file, array)
                (folder / f"{OUTPUT}_{kind}.partial").replace(folder / f"{OUTPUT}_{kind}.npy")
            click.echo(f"{name}: neighbour ids, with any {np.mean(ids_out[:, 0] >= 0):.1%}, mean cosine {cos_out[has].astype(np.float32).mean():.3f}")
        for suffix, last_day in versions:
            out = outs[suffix]
            out[~has] = 0
            with open(folder / f"{OUTPUT}{suffix}.partial", "wb") as file:  # a run starting meanwhile must not map a half-written .npy
                np.save(file, out)
            (folder / f"{OUTPUT}{suffix}.partial").replace(folder / f"{OUTPUT}{suffix}.npy")
            v = out.astype(np.float32)
            if RAW:
                click.echo(f"{name}{suffix}: {len(inverse)} candidates, first / last neighbour cosine {v[has, 0].mean():.3f} / {v[has, 3 * K - 3].mean():.3f}, first shows log {v[has, 1].mean():.2f}, {time.time() - started:.0f}s")
            elif RADIUS:
                click.echo(f"{name}{suffix}: {len(inverse)} candidates, mean count inside cosine " + ", ".join(f"{t}: {np.expm1(v[has, 4 * j]).mean():.1f} (none {np.mean(v[has, 4 * j] == 0):.1%}, all K {np.mean(np.expm1(v[has, 4 * j]) >= K - 0.5):.1%})" for j, t in enumerate(RADIUS)) + f", {time.time() - started:.0f}s")
            elif CONTEXT or STRONG or RESIDUAL:
                click.echo(f"{name}{suffix}: {len(inverse)} candidates, column means " + " ".join(f"{x:+.3f}" for x in v[has].mean(0)) + (f", own shows {v[:, 8].mean():.1%}" if CONTEXT else "") + f", {time.time() - started:.0f}s")
            else:
                click.echo(f"{name}{suffix}: {len(inverse)} candidates, mean cosine of the nearest {v[has, 3].mean():.3f}, shows log {v[has, 0].mean():.2f}, "
                           f"click ratio log {v[has, 2].mean():+.3f}, {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
