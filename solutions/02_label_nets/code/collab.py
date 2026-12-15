"""Collaborative signal: users with a similar history vote for candidates with their own histories.

    python collab.py --target val --target test --target train:M

For a feed with history H every voter feed gets a weight: the sum over shared history items of 1/sqrt(item
popularity), divided by the square root of the voter's history size. A candidate then gets the sum of the
weights of the voters whose history contains it, times 1/sqrt(its popularity).

Voters: train feeds for train and val targets, train and val feeds for test targets, and always at least
3 days older than the target feed. Val targets never see test histories, so the measurement on val repeats
the conditions of test.

Leak protection. The history of a later feed of the same user contains the clicks of an earlier one
(COMPETITION.md), so a voter is dropped when it is the target feed itself, a feed of the same known user, or
a feed whose history nearly coincides with the target's (more than HALF of the smaller history is shared):
the last rule also removes other feeds of unidentified users (user_id 0).

Output: collab3.npy in the nn cache folder of the target, float16 [candidates, 5], all log1p:
  0 history votes x1000   1 number of voters   2 click votes x1000 (voters vote with what they clicked in their feeds)
  3, 4 the same two votes when only the RECENT newest events of the target history choose and weigh the voters.
collab3-stale.npy for val: voters from train up to 14.09.
Plan IN1: --alpha A weighs an item by 1/popularity^A instead of 1/sqrt, --voter-norm log divides a voter by
log(1 + history size) instead of its square root; --name sets the file name (collab3 by default). collab.npy (columns 0-1) and collab2.npy (columns 0-2)
are earlier files of the same scores.
CT1 (20.11): --decay D multiplies a voter's weight by 0.5^(age / D days) (age = target day - voter day).
S4 (20.11): --by-category: for a candidate of category c the voter weights count only the shared history items of
category c (the leak rules stay those of the whole history); output [candidates, 3]: history votes x1000, voters,
click votes x1000 (log1p), no "recent" columns.
NB3 (20.11, user's idea): --skips: the same voters vote with what they were shown in their own train feeds and did not
click, at every place of the feed: [candidates, 2] log1p x1000 of skip votes (0) unweighted, (1) weighted by the
examination curve e(place) = click rate of the place / click rate of the top (a deep skip may be unseen). Train voters
only (val feeds are in random order: their places mean nothing); written as <name>. Memory: the two item x voter
matrices are built once; the first run with three matrices next to a training run got that run OOM-killed.
NB4 (22.11): --skips --cascade: the same two columns split by the cascade model instead: (0) skips above the voter's
last click in that feed (surely seen and passed over), (1) skips below it or in a feed without a click (maybe unseen).
NB7 (22.11): --skips --click-depth: the same two columns from the voters' clicks: weighted by 1 / examination(place), and from place 10 on.
W1 (22.11): COLLAB_TYPES=1 (or 2,3,4 ...) builds the votes from the history events of those types only.
NB8 (23.11): COLLAB_NEIGHBOURS=nb8en (with --skips): the votes of the same voters for the K nearest items of the candidate
(embedding_neighbours.py items with EN2_IDS=1), cosine-weighted mean: a cold candidate gets the skips of its near copies.
NB5r (22.11): --skips --recent-voters: the NB3 columns with the voters of the "recent" collab3 columns (3-4).
"""

import multiprocessing
import time

import click
import numpy as np
import polars as pl
import scipy.sparse as sp

import features
import item_stats
import train_nn

ITEMS = 111_400_000
CHUNK, HALF = 1000, 0.5
WORKERS = int(__import__("os").environ.get("COLLAB_WORKERS", 8))
NEIGHBOURS = __import__("os").environ.get("COLLAB_NEIGHBOURS", "")  # NB8: prefix of <prefix>_ids.npy / _cos.npy in the target folder; votes for those neighbours instead of the candidate
STALE_DAY = 8  # 14.09, the last day of the `stale` train
LAG = int(__import__("os").environ.get("COLLAB_LAG", 3))  # days between a voter feed and the target feed, at least (AU11: COLLAB_LAG=7 for the -lag7 train copies)
REAL_POS = __import__("os").environ.get("AVITO_REAL_POS", "0") == "1"  # POS1: places from the `pos` column instead of the list index
RECENT = 20  # newest events of the target history for the "recent" votes
SIM = [float(x) for x in __import__("os").environ.get("COLLAB_SIM", "").split(",") if x]  # CLR (28.11, user's idea): voters by a similarity threshold, not all of them - per threshold t on the cosine of the two histories |A & B| / sqrt(|A| |B|): number of voters, their history votes, their click votes
SHARED = {}  # big read-only objects for forked workers
TYPES = [int(x) for x in __import__("os").environ.get("COLLAB_TYPES", "").split(",") if x]  # W1 (22.11): only history events of these types, voters and targets alike


def histories(split: str, size: str | None) -> tuple:
    """Distinct (feed row, item) pairs of the histories of a split, user and timestamp per feed, and (feed row, clicked item) pairs; cache order."""
    rows, items, users, stamps, click_rows, click_items, recents, categories, count = [], [], [], [], [], [], [], [], 0
    files = features.parts(split, size)
    labeled = split != "test"
    for start in range(0, len(files), 16):
        feeds = pl.concat([pl.read_parquet(part, columns=["user_id", "timestamp", "history__item_id", "history__category_id"] + (["history__event_type"] if TYPES else []) + (["item_id", "target"] if labeled else [])) for part in files[start : start + 16]])
        if labeled:
            sizes = feeds["item_id"].list.len().to_numpy()
            clicked = feeds["target"].explode().to_numpy() == 1
            click_rows.append((np.repeat(np.arange(len(feeds), dtype=np.int32), sizes) + count)[clicked])
            click_items.append(feeds["item_id"].explode().to_numpy()[clicked])
        lengths = feeds["history__item_id"].list.len().to_numpy()
        position = np.arange(lengths.sum()) - np.repeat(np.cumsum(lengths) - lengths, lengths)  # 0 = the newest event
        pairs = pl.DataFrame({"row": np.repeat(np.arange(len(feeds), dtype=np.int32), lengths) + count, "item": feeds["history__item_id"].explode().drop_nulls().to_numpy(), "position": position,
                              "category": feeds["history__category_id"].explode().drop_nulls().to_numpy()})
        if TYPES:  # W1: votes by event type groups
            pairs = pairs.filter(pl.Series(feeds["history__event_type"].explode().drop_nulls().to_numpy()).is_in(TYPES))
        pairs = pairs.group_by("row", "item").agg(pl.col("position").min(), pl.col("category").first())
        categories.append(pairs["category"].to_numpy())
        rows.append(pairs["row"].to_numpy())
        items.append(pairs["item"].to_numpy())
        recents.append(pairs["position"].to_numpy() < RECENT)
        users.append(feeds["user_id"].to_numpy())
        stamps.append(feeds["timestamp"].to_numpy())
        count += len(feeds)
    clicks = (np.concatenate(click_rows), np.concatenate(click_items)) if labeled else (np.zeros(0, np.int32), np.zeros(0, np.int32))
    SHARED.setdefault("pair_categories", []).append((np.concatenate(items), np.concatenate(categories)))  # S4: the category of every history item
    return np.concatenate(rows), np.concatenate(items), np.concatenate(users), np.concatenate(stamps), *clicks, np.concatenate(recents)


def skipped(split: str, size: str | None, clicks: bool = False):
    """NB3: (feed row, item, place) of every non-clicked candidate, cache order (the same parts and order as histories)."""
    rows, items, places, above, clicks_at, shown_at, count = [], [], [], [], np.zeros(401), np.zeros(401), 0
    for part in features.parts(split, size):
        real = REAL_POS and "pos" in pl.read_parquet_schema(part)  # POS1 (28.11): the production place, not the list index
        feeds = pl.read_parquet(part, columns=["item_id", "target"] + (["pos"] if real else []))
        sizes = feeds["item_id"].list.len().to_numpy()
        place = feeds["pos"].explode().to_numpy().astype(np.int32) if real else (np.arange(sizes.sum()) - np.repeat(np.cumsum(sizes) - sizes, sizes)).astype(np.int32)
        target = feeds["target"].explode().to_numpy()
        clicks_at += np.bincount(np.minimum(place, 400), weights=(target == 1).astype(np.float64), minlength=401)
        shown_at += np.bincount(np.minimum(place, 400), minlength=401)
        off = (target == 1) if clicks else (target != 1)  # NB7: the clicks of the voters with their places
        feed_of = np.repeat(np.arange(len(feeds)), sizes)
        last = np.full(len(feeds), -1, dtype=np.int64)
        np.maximum.at(last, feed_of[target == 1], place[target == 1])
        above.append((place < last[feed_of])[off])
        rows.append((np.repeat(np.arange(len(feeds), dtype=np.int32), sizes) + count)[off])
        items.append(feeds["item_id"].explode().to_numpy()[off])
        places.append(place[off])
        count += len(feeds)
    rate = clicks_at / np.maximum(shown_at, 1)
    examination = np.clip(rate / max(rate[0], 1e-6), 0.05, 1.0).astype(np.float32)
    return np.concatenate(rows), np.concatenate(items), np.concatenate(places), examination, np.concatenate(above)


def matrix(rows: np.ndarray, columns: np.ndarray, height: int, width: int) -> sp.csr_matrix:
    return sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, columns)), shape=(height, width))


def work(bounds: tuple[int, int]) -> tuple[int, np.ndarray, np.ndarray]:
    """Vote scores of the candidates of target feeds [first, last)."""
    first, last = bounds
    history, voters_by_item, weight = SHARED["history"], SHARED["voters_by_item"], SHARED["weight"]
    part = history[first:last]
    # One product for two sums over shared history items: their number (real part) and their rarity weights (imaginary part).
    both = sp.csr_matrix((1 + 1j * weight[part.indices], part.indices, part.indptr), shape=part.shape, dtype=np.complex64)
    overlap = (both @ voters_by_item).tocoo()  # targets x voters
    shared, weighted = overlap.data.real, overlap.data.imag
    target_size, voter_size = SHARED["target_size"][first:last], SHARED["voter_size"]
    drop = shared > HALF * np.maximum(np.minimum(target_size[overlap.row], voter_size[overlap.col]), 1)
    target_user = SHARED["target_user"][first:last][overlap.row]
    drop |= (target_user != 0) & (target_user == SHARED["voter_user"][overlap.col])
    if SHARED["same_rows"]:
        drop |= overlap.col == overlap.row + first
    if SHARED["allowed"] is not None:
        drop |= ~SHARED["allowed"][overlap.col]
    # Voters are at least LAG days older than the target feed: val starts 3 days after the end of train, and
    # without the lag train candidates would get votes from same-day and later histories that val and test never have.
    drop |= SHARED["voter_day"][overlap.col] > SHARED["target_day"][first:last][overlap.row] - LAG
    keep = ~drop
    voter_scale = SHARED["voter_scale"]
    factor = np.ones(int(keep.sum()), dtype=np.float32)
    if SHARED["decay"]:  # CT1: older voters weigh less
        age = SHARED["target_day"][first:last][overlap.row[keep]] - SHARED["voter_day"][overlap.col[keep]]
        factor = (0.5 ** (np.maximum(age, 0) / SHARED["decay"])).astype(np.float32)
    values = (weighted[keep] * voter_scale[overlap.col[keep]] * factor).astype(np.float32)
    neighbours = sp.csr_matrix((values, (overlap.row[keep], overlap.col[keep])), shape=overlap.shape)
    # The same voters, weighted only by the newest events of the target history: what the user wants right now.
    allowed = sp.csr_matrix((factor, (overlap.row[keep], overlap.col[keep])), shape=overlap.shape)
    recent_part = SHARED["recent"][first:last]
    recent = (recent_part.multiply(weight).tocsr() @ voters_by_item).multiply(allowed).multiply(voter_scale).tocsr()
    # Votes are needed only for the candidates of these feeds: take the voter lists of those items alone.
    start, stop = SHARED["offsets"][first], SHARED["offsets"][last]
    columns = SHARED["candidate_column"][start:stop]
    feed = np.repeat(np.arange(last - first), np.diff(SHARED["offsets"][first : last + 1]))
    known = columns >= 0
    wanted = np.unique(columns[known])
    position = np.searchsorted(wanted, columns[known])
    histories_of, clicks_of = voters_by_item[wanted].T.tocsr(), SHARED["clicks_by_item"][wanted].T.tocsr()

    def votes(weights, source, scale=None):
        result = np.zeros(stop - start, dtype=np.float32)
        result[known] = np.asarray((weights @ source).tocsr()[feed[known], position]).ravel()
        if scale is not None:
            result[known] *= scale[columns[known]]
        return result

    if SHARED["skips"]:  # NB3: skip votes of the same voters
        chosen = recent if SHARED.get("recent_voters") else neighbours  # NB5r: voters chosen by the recent part of the target history
        return first, np.stack([votes(chosen, matrix_[wanted].T.tocsr()) for matrix_ in SHARED["skips_by_item"]], axis=1)
    if SHARED["by_category"]:  # S4: per category of the candidates, voters weighted by the shared items of that category only
        candidate_category = SHARED["candidate_category"][start:stop]
        column_category = SHARED["column_category"]
        out = np.zeros((stop - start, 3), dtype=np.float32)
        allowed_scaled = allowed.multiply(voter_scale).tocsr()
        for c in np.unique(candidate_category[known]):
            inside = column_category[part.indices] == c
            part_c = sp.csr_matrix(((weight[part.indices] * inside).astype(np.float32), part.indices, part.indptr), shape=part.shape)
            part_c.eliminate_zeros()
            if part_c.nnz == 0:
                continue
            near_c = (part_c @ voters_by_item).multiply(allowed_scaled).tocsr()
            select = known & (candidate_category == c)
            rows_c, cols_c = feed[select], np.searchsorted(wanted, columns[select])
            out[select, 0] = np.asarray((near_c @ histories_of).tocsr()[rows_c, cols_c]).ravel() * weight[columns[select]]
            out[select, 1] = np.diff(near_c.indptr)[rows_c]
            out[select, 2] = np.asarray((near_c @ clicks_of).tocsr()[rows_c, cols_c]).ravel()
        return first, out
    if SIM:  # CLR: the same voters and weights, kept only when the history cosine reaches each threshold
        cosine = shared[keep] / np.sqrt(np.maximum(target_size[overlap.row[keep]], 1) * voter_size[overlap.col[keep]])
        if first == 0:
            print("CLR: history cosine of the kept voters, quantiles 50/90/99/99.9%: " + " ".join(f"{q:.4f}" for q in np.quantile(cosine, [0.5, 0.9, 0.99, 0.999])) + ", share at or above " + " ".join(f"{t}: {np.mean(cosine >= t):.3%}" for t in SIM), flush=True)
        out = []
        for t in SIM:
            inside = cosine >= t
            near = sp.csr_matrix((values[inside], (overlap.row[keep][inside], overlap.col[keep][inside])), shape=overlap.shape)
            out += [np.diff(near.indptr)[feed].astype(np.float32), votes(near, histories_of, weight), votes(near, clicks_of)]
        return first, np.stack(out, axis=1)
    count = np.diff(neighbours.indptr)[feed].astype(np.float32)
    # history votes, number of voters, click votes (voters vote with what they clicked in their own feeds), then the two "recent" versions
    return first, np.stack([votes(neighbours, histories_of, weight), count, votes(neighbours, clicks_of), votes(recent, histories_of, weight), votes(recent, clicks_of)], axis=1)


def scores(history: sp.csr_matrix, recent: sp.csr_matrix, target_user: np.ndarray, target_day: np.ndarray, folder, same_rows: bool, allowed: np.ndarray | None) -> np.ndarray:
    offsets, item = np.load(folder / "offsets.npy"), np.load(folder / "item_id.npy").astype(np.int64)
    column = np.where(item < ITEMS, SHARED["column_of"][np.minimum(item, ITEMS - 1)], -1)
    if NEIGHBOURS:  # NB8: votes for the K nearest items of the candidate (embedding_neighbours.py EN2_IDS=1), cosine-weighted mean
        ids, cosines = np.load(folder / f"{NEIGHBOURS}_ids.npy").astype(np.int64), np.load(folder / f"{NEIGHBOURS}_cos.npy").astype(np.float32)
        columns_k = [np.where((ids[:, k] >= 0) & (ids[:, k] < ITEMS), SHARED["column_of"][np.clip(ids[:, k], 0, ITEMS - 1)], -1) for k in range(ids.shape[1])]
        cosines = np.where(np.stack(columns_k, 1) >= 0, cosines, 0)
        del ids
    SHARED.update(history=history, recent=recent, target_user=target_user, target_size=np.asarray(history.sum(1)).ravel(), offsets=offsets, candidate_column=column, same_rows=same_rows, allowed=allowed, target_day=target_day,
                  candidate_category=np.load(folder / "category.npy").astype(np.int16))
    width = 3 * len(SIM) if SIM else 2 if SHARED["skips"] else 3 if SHARED["by_category"] else 5
    result = np.zeros((len(item), width), dtype=np.float16)
    bounds = [(first, min(first + CHUNK, history.shape[0])) for first in range(0, history.shape[0], CHUNK)]
    started = time.time()
    scale = [3 * j + k for j in range(len(SIM)) for k in (1, 2)] if SIM else [0, 1] if SHARED["skips"] else [0, 2] if SHARED["by_category"] else [0, 2, 3, 4]
    if NEIGHBOURS:
        total = np.zeros((len(item), width), dtype=np.float32)
        for k, column_k in enumerate(columns_k):
            SHARED["candidate_column"] = column_k
            with multiprocessing.get_context("fork").Pool(WORKERS) as pool:
                for first, values in pool.imap_unordered(work, bounds):
                    total[offsets[first] : offsets[first] + len(values)] += values * cosines[offsets[first] : offsets[first] + len(values), k : k + 1]
            click.echo(f"  neighbour {k + 1}/{len(columns_k)}: {time.time() - started:.0f}s")
        total /= np.maximum(cosines.sum(1, keepdims=True), 1e-6)
        total[:, scale] *= 1000
        result[:] = np.log1p(total)
        click.echo(f"  {history.shape[0]} feeds in {time.time() - started:.0f}s")
        return result
    with multiprocessing.get_context("fork").Pool(WORKERS) as pool:
        for first, values in pool.imap_unordered(work, bounds):
            values[:, scale] *= 1000
            result[offsets[first] : offsets[first] + len(values)] = np.log1p(values)
    click.echo(f"  {history.shape[0]} feeds in {time.time() - started:.0f}s")
    return result


def save(folder, name: str, array: np.ndarray) -> None:
    temporary = folder / f"{name}.partial"
    with open(temporary, "wb") as file:
        np.save(file, array)
    temporary.replace(folder / f"{name}.npy")
    if SIM:
        click.echo(f"{folder.name}/{name}: {len(array)} candidates; per history-cosine threshold: " + ", ".join(f"{t}: with voters {np.mean(array[:, 3 * j] > 0):.1%}, mean voters {np.expm1(array[:, 3 * j].astype(np.float32)).mean():.1f}, with click votes {np.mean(array[:, 3 * j + 2] > 0):.1%}" for j, t in enumerate(SIM)))
        return
    click.echo(f"{folder.name}/{name}: {len(array)} candidates, with votes {np.mean(array[:, 0] > 0):.1%}" + (f", with click votes {np.mean(array[:, 2] > 0):.1%}" if array.shape[1] > 2 else "") + (f", with recent votes {np.mean(array[:, 3] > 0):.1%}" if array.shape[1] > 3 else ""))


@click.command()
@click.option("--target", multiple=True, required=True, help="val, test or train:<size>; several allowed.")
@click.option("--alpha", default=0.5, help="item weight 1/popularity^alpha (IN1)")
@click.option("--voter-norm", type=click.Choice(["sqrt", "log"]), default="sqrt", help="voter weight divided by sqrt(size) or log(1 + size) (IN1)")
@click.option("--name", default="collab3", help="output file name")
@click.option("--decay", default=0.0, help="CT1: half-life of a voter's weight in days (0 = off)")
@click.option("--by-category", is_flag=True, help="S4: voters weighted by the shared items of the candidate's category only")
@click.option("--skips", is_flag=True, help="NB3: skip votes (shown in the voter's train feed, not clicked), 3 columns")
@click.option("--click-depth", is_flag=True, help="NB7 (with --skips): the votes are the voters' clicks weighted by 1 / examination(place), and their clicks from place 10 on")
@click.option("--recent-voters", is_flag=True, help="NB5r (with --skips): voters chosen and weighed by the recent events of the target history")
@click.option("--cascade", is_flag=True, help="NB4 (with --skips): columns split above / below the voter's last click")
def main(target, alpha, voter_norm, name, decay, by_category, skips, cascade, recent_voters, click_depth):
    out = name
    SHARED.update(decay=decay, by_category=by_category, skips=skips, recent_voters=recent_voters)
    started = time.time()
    rows, items, users, stamps, click_rows, click_items, recents = histories("train", "L")
    train_feeds = len(users)
    extra = histories("val", None)
    if __import__("os").environ.get("COLLAB_NO_VAL_CLICKS") == "1":  # AUD2 (3.12): leak check - the val file must not change without val labels
        extra = (*extra[:4], np.zeros(0, np.int32), np.zeros(0, np.int32), extra[6])
    if skips:  # LK1 (29.11): read before the vocabulary - every item shown in train is in it, not only the clicked ones
        skip_rows, skip_items, skip_places, examination, skip_above = skipped("train", "L", clicks=click_depth)
    # LK1 (29.11): with --skips the vocabulary used to hold the histories and the CLICKED items
    # only, so a skip vote could reach a candidate of a labelled feed through its own click (train, val) but never on test.
    # Now the shown items of train are in it too: whether a candidate can get a skip vote depends on its shows, not its label.
    unique = np.unique(np.concatenate([items, extra[1], click_items, extra[5]] + ([skip_items[skip_items < ITEMS]] if skips else [])))
    column_of = np.full(ITEMS, -1, dtype=np.int32)
    column_of[unique] = np.arange(len(unique), dtype=np.int32)
    column_category = np.full(len(unique), -999, dtype=np.int16)
    for pair_items, pair_categories in SHARED.pop("pair_categories"):
        column_category[column_of[pair_items]] = pair_categories
    SHARED["column_category"] = column_category
    train = matrix(rows, column_of[items], train_feeds, len(unique))
    train_recent = matrix(rows[recents], column_of[items[recents]], train_feeds, len(unique))
    val = matrix(extra[0], column_of[extra[1]], len(extra[2]), len(unique))
    val_recent = matrix(extra[0][extra[6]], column_of[extra[1][extra[6]]], len(extra[2]), len(unique))
    train_clicks = matrix(click_rows, column_of[click_items], train_feeds, len(unique))
    val_clicks = matrix(extra[4], column_of[extra[5]], len(extra[2]), len(unique))
    if skips:
        inside = skip_items < ITEMS
        skip_columns = column_of[np.minimum(skip_items, ITEMS - 1)]
        inside &= skip_columns >= 0  # items nobody has in a history or a click: no voter could match them anyway
        skip_rows, skip_columns, skip_places, skip_above = skip_rows[inside], skip_columns[inside], skip_places[inside], skip_above[inside]
        shape = (train_feeds, len(unique))
        # item x voter (transposed) right away; a bigger voter set (test: train + val) only widens the shape
        if click_depth:  # NB7: a click deep in the feed (rarely examined) says more: weight 1 / examination(place); and the clicks from place 10 on
            SHARED["skip_items"] = [sp.csr_matrix(((1 / examination[np.minimum(skip_places, 400)]).astype(np.float32), (skip_columns, skip_rows)), shape=shape[::-1]),
                                    sp.csr_matrix(((skip_places >= 10).astype(np.float32), (skip_columns, skip_rows)), shape=shape[::-1])]
            SHARED["skip_items"][1].eliminate_zeros()
            click.echo(f"NB7: {len(skip_rows)} voter clicks, {np.mean(skip_places >= 10):.1%} from place 10 on")
        elif cascade:  # NB4: seen-and-passed (above the voter's last click) vs maybe unseen
            SHARED["skip_items"] = [sp.csr_matrix((skip_above.astype(np.float32), (skip_columns, skip_rows)), shape=shape[::-1]),
                                    sp.csr_matrix(((~skip_above).astype(np.float32), (skip_columns, skip_rows)), shape=shape[::-1])]
            for m in SHARED["skip_items"]:
                m.eliminate_zeros()
            click.echo(f"cascade: {skip_above.mean():.1%} of the skips lie above the voter's last click")
        else:
            SHARED["skip_items"] = [sp.csr_matrix((np.ones(len(skip_rows), np.float32), (skip_columns, skip_rows)), shape=shape[::-1]),
                                    sp.csr_matrix((examination[np.minimum(skip_places, 400)], (skip_columns, skip_rows)), shape=shape[::-1])]
        click.echo(f"skips: {len(skip_rows)} non-clicked train shows, examination at 0/5/20/50: " + " ".join(f"{examination[k]:.3f}" for k in (0, 5, 20, 50)))
        del skip_rows, skip_items, skip_places, skip_columns, skip_above
    del rows, items
    click.echo(f"voters: {train_feeds} train feeds, {train.nnz} history entries, {len(unique)} items, {time.time() - started:.0f}s")
    origin = int(item_stats.day_of(np.load(train_nn.cache_folder("train", "M") / "timestamp.npy")).min())
    day, val_day = item_stats.day_of(stamps) - origin, item_stats.day_of(extra[3]) - origin

    def voters(matrix_, users_, days_, clicks_):
        SHARED.update(voter_day=days_, clicks_by_item=clicks_.T.tocsr())
        if skips:  # voters beyond train (val, for test) have no skips
            SHARED["skips_by_item"] = [sp.csr_matrix((m.data, m.indices, m.indptr), shape=(m.shape[0], matrix_.shape[0])) for m in SHARED["skip_items"]]
        popularity = np.asarray(matrix_.sum(0)).ravel()
        size_ = np.maximum(np.asarray(matrix_.sum(1)).ravel(), 1)
        SHARED.update(voters_by_item=matrix_.T.tocsr(), weight=(np.maximum(popularity, 1) ** -alpha).astype(np.float32),
                      voter_size=size_, voter_user=users_, column_of=column_of,
                      voter_scale=(1 / (np.sqrt(size_) if voter_norm == "sqrt" else np.log1p(size_))).astype(np.float32))

    for name in target:
        if name == "test":
            continue
        voters(train, users, day, train_clicks)
        if name == "val":
            folder = train_nn.cache_folder("val", None)
            save(folder, out, scores(val, val_recent, extra[2], val_day, folder, False, None))
            save(folder, f"{out}-stale", scores(val, val_recent, extra[2], val_day, folder, False, day <= STALE_DAY))
        else:
            size = name.split(":")[1]
            folder = train_nn.cache_folder("train", size)
            feeds = len(np.load(folder / "offsets.npy")) - 1  # a train size is a prefix of the train parts
            save(folder, out, scores(train[:feeds], train_recent[:feeds], users[:feeds], day[:feeds], folder, True, None))
        click.echo(f"{name} done, {time.time() - started:.0f}s")
    if "test" in target:
        test = histories("test", None)
        known = test[1] < ITEMS
        inside = column_of[np.minimum(test[1], ITEMS - 1)] >= 0
        history = matrix(test[0][known & inside], column_of[test[1][known & inside]], len(test[2]), len(unique))
        newest = known & inside & test[6]
        test_recent = matrix(test[0][newest], column_of[test[1][newest]], len(test[2]), len(unique))
        voters(sp.vstack([train, val]).tocsr(), np.concatenate([users, extra[2]]), np.concatenate([day, val_day]), sp.vstack([train_clicks, val_clicks]).tocsr())
        folder = train_nn.cache_folder("test", None)
        save(folder, out, scores(history, test_recent, test[2], item_stats.day_of(test[3]) - origin, folder, False, None))
        click.echo(f"test done, {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
