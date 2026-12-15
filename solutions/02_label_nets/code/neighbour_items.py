"""Plan line C: the items of similar users as a second history.

    python neighbour_items.py --target val --target train:M

The votes of collab.py reach only the candidates that the voters themselves saw (21% of the candidates). Here every
feed gets the TOP items its voters interacted with, as vectors: the network then looks at them with attention and a
learned similarity, the way it looks at the user's own history.

Voters, their weights and every leak rule are those of collab.py (collab.work): not the feed itself, not a feed of the
same user, not a nearly identical history, at least LAG days older. Of the voters only the NEIGHBOURS heaviest are
kept. An item scores the sum of the weights of the voters that have it in their history, times its rarity weight;
items of the feed's own history are left out (the network already sees them), and so are items without a train vector.

Output in the nn cache folder of the target (and `-stale` versions for val, voters up to 14.09):
  neigh_item.npy   int32 [feeds, TOP]  row of the item vector: train table rows (+1) for train sizes; for val and test
                                       rows of neigh_table.npy (+1); 0 = empty
  neigh_score.npy  float16 [feeds, TOP, 2]  log1p of the history score x1000 and of the click score x1000
  neigh_table.npy  int8 [items, 128]   val and test only: the vectors of the items above (they are train items)

NA1 (29.11, user's idea: cross-attention to the histories of the neighbours): --events 16x8 --name neighev writes, instead of
the TOP aggregated items, the 8 newest history events of each of the 16 heaviest voters (same voters and leak rules),
skipping events whose item is in the feed's own history or has no train vector; slot = voter rank * 8 + event rank.
  neighev_item.npy   int32 [feeds, 128]     as neigh_item
  neighev_score.npy  float16 [feeds, 128, 4]  already scaled for the network (it divides by 4): log1p(voter weight x1000),
                     4 x strong event (type != 1), 4 x log1p(place in the voter's history) / log1p(256), 4 x voter rank / 16
  neighev_table.npy  val and test, as neigh_table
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
import train_nn

NEIGHBOURS, TOP = 50, 64
SHARED = collab.SHARED
SCAN = 64  # NA1: newest events of a voter looked at to find its EVENTS kept ones


def vector_rows() -> np.ndarray:
    """Row of the train embedding table for every item id (-1 = no vector there)."""
    rows = np.full(collab.ITEMS, -1, dtype=np.int32)
    files = features.parts("train", "L")
    for start in range(0, len(files), 16):
        frame = pl.concat([pl.read_parquet(part, columns=["item_id", "item_id__embedding_idx", "history__item_id", "history__item_id__embedding_idx"]) for part in files[start : start + 16]])
        for item, index in (("item_id", "item_id__embedding_idx"), ("history__item_id", "history__item_id__embedding_idx")):
            pairs = frame.select(pl.col(item).explode().alias("item"), pl.col(index).explode().alias("index")).drop_nulls().filter((pl.col("index") >= 0) & (pl.col("item") < collab.ITEMS)).unique()
            rows[pairs["item"].to_numpy()] = pairs["index"].to_numpy()
    return rows


def heaviest(matrix: sp.csr_matrix, count: int) -> sp.csr_matrix:
    """Keep the `count` largest entries of every row."""
    matrix = matrix.tocsr()
    lengths = np.diff(matrix.indptr)
    keep = np.ones(matrix.nnz, dtype=bool)
    for row in np.flatnonzero(lengths > count):
        start, stop = matrix.indptr[row], matrix.indptr[row + 1]
        keep[start + np.argpartition(matrix.data[start:stop], -count)[:-count]] = False
    row_of = np.repeat(np.arange(matrix.shape[0]), lengths)
    return sp.csr_matrix((matrix.data[keep], (row_of[keep], matrix.indices[keep])), shape=matrix.shape)


def work(bounds: tuple[int, int]):
    """Top items of the voters of target feeds [first, last): columns, history scores, click scores."""
    first, last = bounds
    history, voters_by_item, weight = SHARED["history"], SHARED["voters_by_item"], SHARED["weight"]
    part = history[first:last]
    if SHARED.get("given") is not None:  # TE2: the neighbours found by the trajectory encoder (cosine weights)
        neighbours = SHARED["given"][first:last]
    else:
        both = sp.csr_matrix((1 + 1j * weight[part.indices], part.indices, part.indptr), shape=part.shape, dtype=np.complex64)
        overlap = (both @ voters_by_item).tocoo()
        shared, weighted = overlap.data.real, overlap.data.imag
        target_size, voter_size = SHARED["target_size"][first:last], SHARED["voter_size"]
        drop = shared > collab.HALF * np.maximum(np.minimum(target_size[overlap.row], voter_size[overlap.col]), 1)
        target_user = SHARED["target_user"][first:last][overlap.row]
        drop |= (target_user != 0) & (target_user == SHARED["voter_user"][overlap.col])
        if SHARED["same_rows"]:
            drop |= overlap.col == overlap.row + first
        if SHARED["allowed"] is not None:
            drop |= ~SHARED["allowed"][overlap.col]
        drop |= SHARED["voter_day"][overlap.col] > SHARED["target_day"][first:last][overlap.row] - collab.LAG
        keep = ~drop
        values = (weighted[keep] / np.sqrt(np.maximum(voter_size[overlap.col[keep]], 1))).astype(np.float32)
        neighbours = heaviest(sp.csr_matrix((values, (overlap.row[keep], overlap.col[keep])), shape=overlap.shape), NEIGHBOURS)
    if SHARED.get("events"):
        return (first, *voter_events(neighbours, part))
    if SHARED.get("votes"):
        return first, last, candidate_votes(neighbours, first, last)
    scores = (neighbours @ SHARED["voter_history"]).multiply(SHARED["usable"]).tocsr()  # targets x items, rarity-weighted, only items with a vector
    scores = (scores - scores.multiply(part)).tocsr()  # without the items of the feed's own history
    scores.eliminate_zeros()
    clicks = (neighbours @ SHARED["voter_clicks"]).tocsr()
    clicks.sort_indices()
    columns = np.full((last - first, TOP), -1, dtype=np.int32)
    result = np.zeros((last - first, TOP, 2), dtype=np.float32)
    for row in range(last - first):
        start, stop = scores.indptr[row], scores.indptr[row + 1]
        if start == stop:
            continue
        data, index = scores.data[start:stop], scores.indices[start:stop]
        if len(data) > TOP:
            chosen = np.argpartition(data, -TOP)[-TOP:]
            data, index = data[chosen], index[chosen]
        order = np.argsort(-data)
        data, index = data[order], index[order]
        columns[row, : len(index)] = index
        result[row, : len(index), 0] = data
        # Click scores by binary search in the row: fancy indexing of a csr row allocates an array of all 95M columns per call.
        click_index, click_data = clicks.indices[clicks.indptr[row] : clicks.indptr[row + 1]], clicks.data[clicks.indptr[row] : clicks.indptr[row + 1]]
        if len(click_index):
            place = np.minimum(np.searchsorted(click_index, index), len(click_index) - 1)
            result[row, : len(index), 1] = np.where(click_index[place] == index, click_data[place], 0)
    return first, columns, result


def voter_events(neighbours: sp.csr_matrix, part: sp.csr_matrix):
    """NA1: the newest events of the heaviest voters of every target row; columns in the space of `unique` (-1 = empty)."""
    voters, events = SHARED["events"]
    coo = neighbours.tocoo()
    order = np.lexsort((-coo.data, coo.row))
    row, voter, weight = coo.row[order], coo.col[order], coo.data[order]
    rank = np.arange(len(row)) - np.searchsorted(row, row)
    chosen = rank < voters
    row, voter, weight, rank = row[chosen], voter[chosen], weight[chosen], rank[chosen]
    ids = SHARED["voter_events"][voter, :SCAN].astype(np.int64)
    strong = SHARED["voter_types"][voter, :SCAN] != 1
    column = np.where((ids >= 0) & (ids < collab.ITEMS), SHARED["column_of"][np.clip(ids, 0, collab.ITEMS - 1)], -1)
    ok = column >= 0
    ok &= SHARED["usable"][np.maximum(column, 0)] > 0
    width = np.int64(len(SHARED["usable"]))
    own = np.repeat(np.arange(part.shape[0], dtype=np.int64), np.diff(part.indptr)) * width + part.indices
    ok &= ~np.isin(row[:, None].astype(np.int64) * width + column, own)
    place = np.cumsum(ok, axis=1) - 1
    ok &= place < events
    r, j = np.nonzero(ok)
    columns = np.full((part.shape[0], voters * events), -1, dtype=np.int32)
    result = np.zeros((part.shape[0], voters * events, 4), dtype=np.float32)
    slot = rank[r] * events + place[r, j]
    columns[row[r], slot] = column[r, j]
    result[row[r], slot] = np.stack([np.log1p(weight[r] * 1000), 4.0 * strong[r, j], 4 * np.log1p(j) / np.log1p(256), 4.0 * rank[r] / voters], axis=1)
    return columns, result


def lookup(matrix: sp.csr_matrix, rows: np.ndarray, columns: np.ndarray) -> np.ndarray:
    """Values of a csr matrix at (row, column) pairs (0 where absent or column < 0)."""
    matrix = matrix.tocsr()
    matrix.sort_indices()
    width = np.int64(matrix.shape[1])
    keys = np.repeat(np.arange(matrix.shape[0], dtype=np.int64), np.diff(matrix.indptr)) * width + matrix.indices
    query = rows.astype(np.int64) * width + np.maximum(columns, 0)
    place = np.minimum(np.searchsorted(keys, query), max(len(keys) - 1, 0))
    found = (len(keys) > 0) & (columns >= 0)
    found = found & (keys[place] == query) if len(keys) else np.zeros(len(query), bool)
    return np.where(found, matrix.data[place] if len(keys) else 0, 0).astype(np.float32)


def candidate_votes(neighbours: sp.csr_matrix, first: int, last: int) -> np.ndarray:
    """TE2: per candidate of the target feeds [first, last): rarity-weighted history vote, number of voters holding it, click vote."""
    offsets, items = SHARED["target_offsets"], SHARED["target_items"]
    a, b = offsets[first], offsets[last]
    owner = np.repeat(np.arange(last - first), np.diff(offsets[first : last + 1]))
    raw = np.asarray(items[a:b]).astype(np.int64)
    column = np.where((raw >= 0) & (raw < collab.ITEMS), SHARED["column_of"][np.clip(raw, 0, collab.ITEMS - 1)], -1)
    history = (neighbours @ SHARED["voter_history"]).multiply(SHARED["weight"]).tocsr()
    holders = ((neighbours > 0).astype(np.float32) @ SHARED["voter_history"]).tocsr()
    clicks = (neighbours @ SHARED["voter_clicks"]).tocsr()
    return np.stack([lookup(history, owner, column), lookup(holders, owner, column), lookup(clicks, owner, column)], axis=1)


def compute_votes(history, folder, given):
    """TE2 votes of every candidate of the target folder: [candidates, 3] log1p(x1000), log1p(count), log1p(x1000)."""
    offsets = np.load(folder / "offsets.npy")
    SHARED.update(history=history, given=given, target_offsets=offsets, target_items=np.load(folder / "item_id.npy", mmap_mode="r"))
    feeds = len(offsets) - 1
    out = np.zeros((offsets[-1], 3), dtype=np.float32)
    bounds = [(first, min(first + collab.CHUNK, feeds)) for first in range(0, feeds, collab.CHUNK)]
    started = time.time()
    with multiprocessing.get_context("fork").Pool(SHARED["workers"]) as pool:
        for done, (first, last, block) in enumerate(pool.imap_unordered(work, bounds)):
            out[offsets[first] : offsets[last]] = block
            if (done + 1) % 200 == 0 or done < 2:
                click.echo(f"  {done + 1}/{len(bounds)} chunks, {time.time() - started:.0f}s", nl=True)
    click.echo(f"  {feeds} feeds in {time.time() - started:.0f}s; candidates with a history vote {np.mean(out[:, 0] > 0):.1%}, with a click vote {np.mean(out[:, 2] > 0):.1%}")
    return np.stack([np.log1p(out[:, 0] * 1000), np.log1p(out[:, 1]), np.log1p(out[:, 2] * 1000)], axis=1).astype(np.float16)


def given_neighbours(name: str, targets: int, voters_count: int) -> sp.csr_matrix:
    """TE2: neighbours of trajectory_encoder.py --neighbours as a targets x voters matrix of cosines."""
    data = np.load(train_nn.cache_folder("train", "M").parent / "te-neighbours" / f"{name}.npz")
    voter, cos = data["voter"], data["cos"].astype(np.float32)
    assert voter.shape[0] == targets and voter.max() < voters_count, (name, voter.shape, targets, voter.max(), voters_count)
    row = np.repeat(np.arange(targets), voter.shape[1])
    keep = (voter.ravel() >= 0) & (cos.ravel() > 0)
    return sp.csr_matrix((cos.ravel()[keep], (row[keep], voter.ravel()[keep])), shape=(targets, voters_count))


def compute(history: sp.csr_matrix, target_user, target_day, same_rows: bool, allowed, given=None):
    SHARED.update(given=given, history=history, target_user=target_user, target_size=np.asarray(history.sum(1)).ravel(), same_rows=same_rows, allowed=allowed, target_day=target_day)
    feeds = history.shape[0]
    top, channels = (SHARED["events"][0] * SHARED["events"][1], 4) if SHARED.get("events") else (TOP, 2)
    columns, values = np.full((feeds, top), -1, dtype=np.int32), np.zeros((feeds, top, channels), dtype=np.float32)
    bounds = [(first, min(first + collab.CHUNK, feeds)) for first in range(0, feeds, collab.CHUNK)]
    started = time.time()
    with multiprocessing.get_context("fork").Pool(SHARED["workers"]) as pool:
        for done, (first, part, result) in enumerate(pool.imap_unordered(work, bounds)):
            columns[first : first + len(part)], values[first : first + len(part)] = part, result
            if (done + 1) % 100 == 0 or done < 3:
                click.echo(f"  {done + 1}/{len(bounds)} chunks, {time.time() - started:.0f}s", nl=True)
    click.echo(f"  {feeds} feeds in {time.time() - started:.0f}s; feeds with items {np.mean((columns >= 0).any(1)):.1%}, mean items {np.mean((columns >= 0).sum(1)):.1f}, with a click score / strong {np.mean(values[..., 1][columns >= 0] > 0):.1%}")
    return columns, values


def store(path, array) -> None:
    """NA1: through a temporary name (a run starting meanwhile never reads a partial file)."""
    with open(f"{path}.partial", "wb") as handle:
        np.save(handle, array)
    __import__("os").replace(f"{path}.partial", path)


def save(folder, suffix: str, columns: np.ndarray, values: np.ndarray, unique: np.ndarray, rows: np.ndarray, compact: bool) -> None:
    """compact: val and test keep their own small table of the vectors; train sizes index the train table."""
    vector = np.where(columns >= 0, rows[unique[np.maximum(columns, 0)]], -1)
    if compact:
        used, inverse = np.unique(vector[vector >= 0], return_inverse=True)
        embeddings = features.item_embeddings("train")
        table = np.zeros((len(used), embeddings.shape[1]), dtype=np.int8)
        for start in range(0, len(used), 500_000):
            table[start : start + 500_000] = embeddings[used[start : start + 500_000]]
        index = np.zeros(vector.shape, dtype=np.int32)
        index[vector >= 0] = inverse + 1
        store(folder / f"{SHARED['name']}_table{suffix}.npy", table)
    else:
        index = (vector + 1).astype(np.int32)
    store(folder / f"{SHARED['name']}_item{suffix}.npy", index)
    store(folder / f"{SHARED['name']}_score{suffix}.npy", (values if SHARED.get("events") else np.log1p(values * 1000)).astype(np.float16))
    click.echo(f"{folder.name}/{SHARED['name']}_item{suffix}: {index.shape}, filled {np.mean(index > 0):.1%}")


@click.command()
@click.option("--target", multiple=True, required=True, help="val, test or train:<size>; several allowed.")
@click.option("--workers", default=8)
@click.option("--events", default="", help="NA1: VOTERSxEVENTS, e.g. 16x8: the newest events of the heaviest voters instead of the top items.")
@click.option("--name", default="neigh", help="prefix of the output files (neighev for --events)")
@click.option("--voters", "voter_kind", default="collab", type=click.Choice(["collab", "te"]), help="TE2: te = the neighbours of trajectory_encoder.py --neighbours")
@click.option("--votes", is_flag=True, help="TE2: write per-candidate votes [candidates, 3] as <name>.npy (an --extra-columns file) instead of tokens")
def main(target, workers, events, name, voter_kind, votes):
    started = time.time()
    SHARED["workers"], SHARED["name"], SHARED["votes"] = workers, name, votes
    assert voter_kind == "te" or not votes, "--votes is meant for the TE2 neighbours"
    te = voter_kind == "te"
    if events:
        assert name != "neigh", "--events writes another source: give it its own --name"
        SHARED["events"] = tuple(int(x) for x in events.split("x"))
    rows, items, users, stamps, click_rows, click_items, recents = collab.histories("train", "L")
    train_feeds = len(users)
    extra = collab.histories("val", None)
    unique = np.unique(np.concatenate([items, extra[1], click_items, extra[5]]))
    column_of = np.full(collab.ITEMS, -1, dtype=np.int32)
    column_of[unique] = np.arange(len(unique), dtype=np.int32)
    train = collab.matrix(rows, column_of[items], train_feeds, len(unique))
    val = collab.matrix(extra[0], column_of[extra[1]], len(extra[2]), len(unique))
    train_clicks = collab.matrix(click_rows, column_of[click_items], train_feeds, len(unique))
    val_clicks = collab.matrix(extra[4], column_of[extra[5]], len(extra[2]), len(unique))
    del rows, items
    vectors = vector_rows()
    SHARED["column_of"] = column_of
    if events:  # NA1: the voters' events in cache order (train L, then val for the test voters); rows checked against collab's order
        import hist_stats
        folder_l = train_nn.cache_folder("train", "L")
        assert np.array_equal(np.load(folder_l / "timestamp.npy"), stamps), "train L cache order differs from collab.histories"
        voter_events = [hist_stats.history_ids("train", "L", folder_l).astype(np.int32)]
        voter_types = [np.asarray(np.load(folder_l / "history_type.npy", mmap_mode="r")).astype(np.int8)]
        folder_v = train_nn.cache_folder("val", None)
        assert np.array_equal(np.load(folder_v / "timestamp.npy"), extra[3]), "val cache order differs from collab.histories"
        val_events, val_types = hist_stats.history_ids("val", None, folder_v).astype(np.int32), np.load(folder_v / "history_type.npy").astype(np.int8)
        SHARED.update(voter_events=voter_events[0], voter_types=voter_types[0])
        click.echo(f"NA1: voter events {voter_events[0].shape}, {time.time() - started:.0f}s")
    click.echo(f"voters: {train_feeds} train feeds, {len(unique)} items, with a train vector {np.mean(vectors[unique] >= 0):.1%}, {time.time() - started:.0f}s")
    origin = int(item_stats.day_of(np.load(train_nn.cache_folder("train", "M") / "timestamp.npy")).min())
    day, val_day = item_stats.day_of(stamps) - origin, item_stats.day_of(extra[3]) - origin

    def voters(matrix_, users_, days_, clicks_):
        popularity = np.asarray(matrix_.sum(0)).ravel()
        weight = (1 / np.sqrt(np.maximum(popularity, 1))).astype(np.float32)
        SHARED.update(voter_day=days_, voters_by_item=matrix_.T.tocsr(), weight=weight, voter_size=np.asarray(matrix_.sum(1)).ravel(), voter_user=users_,
                      voter_history=matrix_.tocsr(), voter_clicks=clicks_.tocsr(), usable=(weight * (vectors[unique] >= 0)).astype(np.float32))

    for name in target:
        if name == "test":
            continue
        voters(train, users, day, train_clicks)
        if name == "val":
            folder = train_nn.cache_folder("val", None)
            for suffix, allowed in (("", None), ("-stale", day <= collab.STALE_DAY)):
                given = given_neighbours(f"val{suffix}", val.shape[0], train_feeds) if te else None
                if votes:
                    store(folder / f"{SHARED['name']}{suffix}.npy", compute_votes(val, folder, given))
                else:
                    save(folder, suffix, *compute(val, extra[2], val_day, False, allowed, given), unique, vectors, True)
        else:
            size = name.split(":")[1]
            folder = train_nn.cache_folder("train", size)
            feeds = len(np.load(folder / "offsets.npy")) - 1
            given = given_neighbours(f"train-{size}", feeds, train_feeds) if te else None
            if votes:
                store(folder / f"{SHARED['name']}.npy", compute_votes(train[:feeds], folder, given))
            else:
                save(folder, "", *compute(train[:feeds], users[:feeds], day[:feeds], True, None, given), unique, vectors, False)
        click.echo(f"{name} done, {time.time() - started:.0f}s")
    if "test" in target:
        test = collab.histories("test", None)
        inside = (test[1] < collab.ITEMS) & (column_of[np.minimum(test[1], collab.ITEMS - 1)] >= 0)
        history = collab.matrix(test[0][inside], column_of[test[1][inside]], len(test[2]), len(unique))
        voters(sp.vstack([train, val]).tocsr(), np.concatenate([users, extra[2]]), np.concatenate([day, val_day]), sp.vstack([train_clicks, val_clicks]).tocsr())
        if events:  # the test voters are train L and val feeds
            SHARED.update(voter_events=np.concatenate([voter_events[0], val_events]), voter_types=np.concatenate([voter_types[0], val_types]))
        folder = train_nn.cache_folder("test", None)
        given = given_neighbours("test", history.shape[0], train_feeds + val.shape[0]) if te else None
        if votes:
            store(folder / f"{SHARED['name']}.npy", compute_votes(history, folder, given))
        else:
            save(folder, "", *compute(history, test[2], item_stats.day_of(test[3]) - origin, False, None, given), unique, vectors, True)
        click.echo(f"test done, {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
