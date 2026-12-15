"""Plan FN: neighbours by feeds. Train feeds that showed the same candidates (the same retrieval context) are the
neighbours of a feed; what happened to a candidate there, and what those people looked at, becomes an input.

    python feed_neighbours.py --target val --target test --target train:M

Neighbours: train feeds sharing candidates with the target, weighted by the sum of 1/sqrt(popularity) of the shared
candidates over sqrt(neighbour size); candidates shown in more than CAP feeds do not choose neighbours (they are in
every context). Leak rules of collab.py: not the feed itself, not a feed of the same known user, not a nearly identical
candidate set (more than HALF of the smaller one shared), at least LAG days older. The TOP heaviest neighbours stay,
weights divided by their mean.

FN1 - feednb.npy, float16 [candidates, 5]: log1p of the weighted shows and clicks of the candidate in the neighbours,
the smoothed click rate there, log of clicks over the clicks expected from the production positions of those shows
(train click rate by position), log1p of the number of neighbours.
FN2 - feedn_item / feedn_score (/ feedn_table for val and test): the ITEMS items with the largest rarity-weighted
history score among the neighbours, without the feed's own history and items without a train vector; the format of
neighbour_items.py, read with --neighbour-items --neighbour-source feedn.
Val also gets the `-stale` versions (neighbours up to 14.09). Test neighbours come from train only, like val.
"""

import multiprocessing
import time

import click
import numpy as np
import polars as pl
import scipy.sparse as sp

import collab
import features
import item_stats
import neighbour_items
import train_nn

TOP, ITEMS, CAP, CHUNK = 200, 64, 5000, 500
SHARED = {}


REAL_POS = __import__("os").environ.get("AVITO_REAL_POS", "0") == "1"  # POS1: positions from the `pos` column (train) instead of the list index; the list order of the files is not the production order (corr 0.41)


def candidates(split: str, size: str | None):
    """(feed row, item, position, click) of every candidate in cache order; user and timestamp per feed."""
    rows, items, positions, target, users, stamps, count = [], [], [], [], [], [], 0
    files = features.parts(split, size)
    labeled = split != "test"
    for start in range(0, len(files), 16):
        real = REAL_POS and "pos" in pl.read_parquet_schema(files[start])  # POS1 (28.11): the production place, not the index in the stored list
        feeds = pl.concat([pl.read_parquet(part, columns=["user_id", "timestamp", "item_id"] + (["target"] if labeled else []) + (["pos"] if real else [])) for part in files[start : start + 16]])
        sizes = feeds["item_id"].list.len().to_numpy()
        rows.append(np.repeat(np.arange(len(feeds), dtype=np.int32), sizes) + count)
        items.append(feeds["item_id"].explode().to_numpy())
        positions.append(feeds["pos"].explode().to_numpy().astype(np.int32) if real else (np.arange(sizes.sum()) - np.repeat(np.cumsum(sizes) - sizes, sizes)).astype(np.int32))
        target.append(feeds["target"].explode().to_numpy().astype(np.int8) if labeled else np.zeros(sizes.sum(), np.int8))
        users.append(feeds["user_id"].to_numpy())
        stamps.append(feeds["timestamp"].to_numpy())
        count += len(feeds)
    return tuple(np.concatenate(part) for part in (rows, items, positions, target, users, stamps))


def work(bounds):
    first, last = bounds
    part = SHARED["target_choose"][first:last]  # popular candidates removed: they are in every context and only cost time
    weight = SHARED["choose_weight"]
    both = sp.csr_matrix((1 + 1j * weight[part.indices], part.indices, part.indptr), shape=part.shape, dtype=np.complex64)
    overlap = (both @ SHARED["voters_by_item"]).tocoo()
    shared, weighted = overlap.data.real, overlap.data.imag
    target_size, voter_size = SHARED["target_size"][first:last], SHARED["voter_size"]
    drop = (shared > collab.HALF * np.maximum(np.minimum(target_size[overlap.row], voter_size[overlap.col]), 1)) | (weighted <= 0)
    target_user = SHARED["target_user"][first:last][overlap.row]
    drop |= (target_user != 0) & (target_user == SHARED["voter_user"][overlap.col])
    if SHARED["same_rows"]:
        drop |= overlap.col == overlap.row + first
    if SHARED["allowed"] is not None:
        drop |= ~SHARED["allowed"][overlap.col]
    drop |= SHARED["voter_day"][overlap.col] > SHARED["target_day"][first:last][overlap.row] - collab.LAG
    keep = ~drop
    values = (weighted[keep] / np.sqrt(np.maximum(voter_size[overlap.col[keep]], 1))).astype(np.float32)
    neighbours = neighbour_items.heaviest(sp.csr_matrix((values, (overlap.row[keep], overlap.col[keep])), shape=overlap.shape), TOP)
    count = np.diff(neighbours.indptr)
    total = np.bincount(np.repeat(np.arange(last - first), count), weights=neighbours.data, minlength=last - first)
    mean = np.where(count > 0, total / np.maximum(count, 1), 1)
    neighbours = (sp.diags(1 / mean.astype(np.float32)) @ neighbours).tocsr()

    # FN1: the candidate's shows, clicks and expected clicks among the neighbours
    start, stop = SHARED["offsets"][first], SHARED["offsets"][last]
    columns = SHARED["candidate_column"][start:stop]
    feed = np.repeat(np.arange(last - first), np.diff(SHARED["offsets"][first : last + 1]))
    known = columns >= 0
    wanted = np.unique(columns[known])
    place = np.searchsorted(wanted, columns[known])
    result = np.zeros((stop - start, 5), dtype=np.float32)
    for index, name in enumerate(("by_item_shows", "by_item_clicks", "by_item_expected")):
        source = SHARED[name][wanted].T.tocsr()  # voters x wanted items
        result[known, index] = np.asarray((neighbours @ source).tocsr()[feed[known], place]).ravel()
    shown, clicked, expected = result[:, 0].copy(), result[:, 1].copy(), result[:, 2].copy()
    result[:, 0], result[:, 1] = np.log1p(shown), np.log1p(clicked)
    result[:, 2] = (clicked + 0.02 * 5) / (shown + 5)
    result[:, 3] = np.log((clicked + 0.05) / (expected + 0.05))
    result[:, 4] = np.log1p(count[feed])

    # FN2: the history items of the neighbours
    if SHARED["voter_history"] is None:
        return first, result, np.full((last - first, ITEMS), -1, dtype=np.int32), np.zeros((last - first, ITEMS, 2), dtype=np.float32)
    return (first, result, *top_items(neighbours, SHARED["target_history"][first:last], SHARED["voter_history"], SHARED["usable"]))


def top_items(neighbours, own, voter_history, usable, count: int = ITEMS):
    """The `count` items with the largest neighbour-weighted, rarity-weighted history score, without the feed's own history."""
    scores = (neighbours @ voter_history).multiply(usable).tocsr()
    scores = (scores - scores.multiply(own)).tocsr()
    scores.eliminate_zeros()
    items_out = np.full((neighbours.shape[0], count), -1, dtype=np.int32)
    scores_out = np.zeros((neighbours.shape[0], count, 2), dtype=np.float32)
    for row in range(neighbours.shape[0]):
        a, b = scores.indptr[row], scores.indptr[row + 1]
        if a == b:
            continue
        data, index = scores.data[a:b], scores.indices[a:b]
        if len(data) > count:
            chosen = np.argpartition(data, -count)[-count:]
            data, index = data[chosen], index[chosen]
        order = np.argsort(-data)
        items_out[row, : len(index)], scores_out[row, : len(index), 0] = index[order], data[order]
    return items_out, scores_out


def compute(target: dict, same_rows: bool, allowed, with_items: bool):
    keep = sp.diags((SHARED["choose_weight"] > 0).astype(np.float32))
    choose = (target["shows"] @ keep).tocsr()
    choose.eliminate_zeros()
    SHARED.update(target_choose=choose, target_size=np.diff(target["shows"].indptr), target_user=target["users"], target_day=target["days"],
                  offsets=target["offsets"], candidate_column=target["column"], same_rows=same_rows, allowed=allowed,
                  target_history=target["history"], voter_history=SHARED["train_history"] if with_items else None)
    feeds = len(target["users"])
    values = np.zeros((target["offsets"][-1], 5), dtype=np.float16)
    items = np.full((feeds, ITEMS), -1, dtype=np.int32)
    scores = np.zeros((feeds, ITEMS, 2), dtype=np.float32)
    bounds = [(first, min(first + CHUNK, feeds)) for first in range(0, feeds, CHUNK)]
    started = time.time()
    with multiprocessing.get_context("fork").Pool(SHARED["workers"]) as pool:
        for done, (first, result, part_items, part_scores) in enumerate(pool.imap_unordered(work, bounds)):
            values[target["offsets"][first] : target["offsets"][first] + len(result)] = result
            items[first : first + len(part_items)], scores[first : first + len(part_items)] = part_items, part_scores
            if (done + 1) % 200 == 0 or done < 2:
                click.echo(f"  {done + 1}/{len(bounds)} chunks, {time.time() - started:.0f}s")
    v = values.astype(np.float32)
    click.echo(f"  {feeds} feeds in {time.time() - started:.0f}s; candidates shown among neighbours {np.mean(v[:, 0] > 0):.1%}, clicked {np.mean(v[:, 1] > 0):.1%}, "
               f"feeds with neighbours {np.mean(v[target['offsets'][:-1], 4] > 0):.1%}; feeds with items {np.mean(items[:, 0] >= 0):.1%}")
    return values, items, scores


def save_items(folder, suffix, items, scores, unique, rows, compact, prefix="feedn"):
    """The format of neighbour_items.save under another prefix (feedn, embn)."""
    vector = np.where(items >= 0, rows[unique[np.maximum(items, 0)]], -1)
    if compact:
        used, inverse = np.unique(vector[vector >= 0], return_inverse=True)
        embeddings = features.item_embeddings("train")
        table = np.zeros((len(used), embeddings.shape[1]), dtype=np.int8)
        for start in range(0, len(used), 500_000):
            table[start : start + 500_000] = embeddings[used[start : start + 500_000]]
        index = np.zeros(vector.shape, dtype=np.int32)
        index[vector >= 0] = inverse + 1
        np.save(folder / f"{prefix}_table{suffix}.npy", table)
    else:
        index = (vector + 1).astype(np.int32)
    np.save(folder / f"{prefix}_item{suffix}.npy", index)
    np.save(folder / f"{prefix}_score{suffix}.npy", np.log1p(scores * 1000).astype(np.float16))


def target_of(split, size, column_of, origin, feeds=None):
    rows, items, _, _, users, stamps = candidates(split, size)
    if feeds is not None:
        inside = rows < feeds
        rows, items, users, stamps = rows[inside], items[inside], users[:feeds], stamps[:feeds]
    n = len(users)
    column = np.where(items < collab.ITEMS, column_of[np.minimum(items, collab.ITEMS - 1)], -1)
    known = column >= 0
    shows = collab.matrix(rows[known], column[known], n, len(SHARED["unique"]))
    shows.data[:] = 1
    hrows, hitems = collab.histories(split, size)[:2]
    if feeds is not None:
        hinside = hrows < feeds
        hrows, hitems = hrows[hinside], hitems[hinside]
    hcolumn = np.where(hitems < collab.ITEMS, column_of[np.minimum(hitems, collab.ITEMS - 1)], -1)
    history = collab.matrix(hrows[hcolumn >= 0], hcolumn[hcolumn >= 0], n, len(SHARED["unique"]))
    offsets = np.r_[0, np.cumsum(np.bincount(rows, minlength=n))]
    folder = train_nn.cache_folder(split, size)
    assert (offsets == np.load(folder / "offsets.npy")).all(), "cache order differs"
    return dict(shows=shows.tocsr(), users=users, days=item_stats.day_of(stamps) - origin, offsets=offsets, column=column, history=history.tocsr())


@click.command()
@click.option("--target", multiple=True, required=True, help="val, test or train:<size>; several allowed.")
@click.option("--workers", default=8)
@click.option("--items/--no-items", default=True, help="Also FN2 (neighbour history items).")
def main(target, workers, items):
    started = time.time()
    SHARED["workers"] = workers
    rows, cand, positions, clicks, users, stamps = candidates("train", "L")
    hrows, hitems = collab.histories("train", "L")[:2]
    unique = np.unique(np.concatenate([cand[cand < collab.ITEMS], hitems[hitems < collab.ITEMS]]))
    column_of = np.full(collab.ITEMS, -1, dtype=np.int32)
    column_of[unique] = np.arange(len(unique), dtype=np.int32)
    SHARED["unique"] = unique
    feeds = len(users)
    column = np.where(cand < collab.ITEMS, column_of[np.minimum(cand, collab.ITEMS - 1)], -1)
    inside = column >= 0
    rows, column, positions, clicks = rows[inside], column[inside], positions[inside], clicks[inside]
    rate = np.bincount(np.minimum(positions, 400), weights=clicks, minlength=401) / np.maximum(np.bincount(np.minimum(positions, 400), minlength=401), 1)
    shows = collab.matrix(rows, column, feeds, len(unique))
    shows.data[:] = 1
    clicked = collab.matrix(rows[clicks == 1], column[clicks == 1], feeds, len(unique))
    expected = sp.csr_matrix((rate[np.minimum(positions, 400)].astype(np.float32), (rows, column)), shape=(feeds, len(unique)))
    del cand, positions, clicks, column
    popularity = np.diff(shows.tocsc().indptr)
    choose = np.where(popularity <= CAP, 1 / np.sqrt(np.maximum(popularity, 1)), 0).astype(np.float32)
    hcolumn = np.where(hitems < collab.ITEMS, column_of[np.minimum(hitems, collab.ITEMS - 1)], -1)
    train_history = collab.matrix(hrows[hcolumn >= 0], hcolumn[hcolumn >= 0], feeds, len(unique)).tocsr()
    hpop = np.asarray(train_history.sum(0)).ravel()
    vectors = neighbour_items.vector_rows()
    by_item = shows.T.tocsr()
    choosing = (sp.diags((choose > 0).astype(np.float32)) @ by_item).tocsr()
    choosing.eliminate_zeros()
    SHARED.update(voters_by_item=choosing, choose_weight=choose, voter_size=np.diff(shows.indptr), voter_user=users,
                  by_item_shows=by_item, by_item_clicks=clicked.T.tocsr(), by_item_expected=expected.T.tocsr(),
                  train_history=train_history, usable=((1 / np.sqrt(np.maximum(hpop, 1))) * (vectors[unique] >= 0)).astype(np.float32))
    del hrows, hitems, rows
    origin = int(item_stats.day_of(np.load(train_nn.cache_folder("train", "M") / "timestamp.npy")).min())
    day = item_stats.day_of(stamps) - origin
    SHARED["voter_day"] = day
    click.echo(f"train L: {feeds} feeds, {shows.nnz} shows, {len(unique)} items, choosing items (shown in <= {CAP} feeds) {np.mean((popularity > 0) & (popularity <= CAP)):.1%}, {time.time() - started:.0f}s")
    for name in target:
        split, size = (name.split(":") + [None])[:2]
        folder = train_nn.cache_folder(split, size)
        count = len(np.load(folder / "offsets.npy")) - 1 if split == "train" else None
        data = target_of(split, size, column_of, origin, count)
        versions = [("", None), ("-stale", day <= collab.STALE_DAY)] if split == "val" else [("", None)]
        for suffix, allowed in versions:
            values, part_items, scores = compute(data, split == "train", allowed, items)
            np.save(folder / f"feednb{suffix}.npy", values)
            if items:
                save_items(folder, suffix, part_items, scores, unique, vectors, split != "train")
        click.echo(f"{name} done, {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
