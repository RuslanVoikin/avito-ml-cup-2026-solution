"""Plan Z25: FF4 inputs of train computed on pseudo-splits with the calendar of val + test.

    python future_pseudo.py --size M

future_f5.py gives every train feed a reference of 7% of train feeds over all 12 train days. Val and test see a
different calendar: 8 days (22.09-29.09) with 23.09 and 25.09 empty and the end of the split after 29.09. So train
gets about twice as many other shows (log1p 0.64 against 0.33-0.37) and symmetric earlier / later coverage, which val
(later 26.5%, earlier 10.8%) and test (17.9%, 25.4%) do not have.

Here every train feed draws a role: a day of the val + test calendar (val days 0, 2; test days 4-7), with the shares
of val and test feeds on those days. Its block starts at (feed day - role day); the reference is the same 7% of train
feeds, taken only on the full days of that block (offsets 0, 2, 4, 5, 6, 7). Days outside train simply have no feeds,
which also mimics the end of the split. The 8 columns keep the meaning of future_f5.py.

Output futurep.npy in train <size>; val and test get a copy of their future.npy (and val of future-valonly.npy) as
futurep.npy (futurep-valonly.npy), so `--future-variant p` reads the same files everywhere.
"""

import shutil

import click
import numpy as np

import future_f5

ROLES = np.array([0, 2, 4, 5, 6, 7])
FULL = np.array([0, 2, 4, 5, 6, 7])  # full days of the block (1 and 3 are almost empty in val)
DAY = 86400


@click.command()
@click.option("--size", default="M")
@click.option("--horizon", is_flag=True, help="Z25q: also write futureq.npy = futurep + log1p(days to the end of the (pseudo-)split).")
@click.option("--seed", default=0, help="FR2: another draw of the reference feeds and the roles, written as futurep-r<seed>.npy (train only).")
@click.option("--roles", "role_source", type=click.Choice(["all", "test-last"]), default="all",
              help="FD2: test-last draws the roles with the day shares of the scored feeds of test (the last feed of every user), writes futurept.npy.")
@click.option("--reference-feeds", default="", help="FR4: per-feed float .npy in train cache feed order (RP4 posterior); the reference is only the feeds above --reference-threshold, thinned per day to the usual density. Writes futurepr.npy.")
@click.option("--reference-threshold", default=0.5)
def main(size, horizon, seed, role_source, reference_feeds, reference_threshold):
    val, test = future_f5.load("val", None), future_f5.load("test", None)
    role_share = []
    for part in (val, test):
        feed_day = (np.load(part["folder"] / "timestamp.npy").astype(np.int64) + 3 * 3600) // DAY
        counts = np.bincount(feed_day - feed_day.min())
        role_share.append(counts[counts > 100])
    role_share = np.concatenate(role_share).astype(np.float64)
    assert len(role_share) == len(ROLES), role_share
    if role_source == "test-last":  # FD2: only the test roles, weighted by the days of the last feed of every test user
        feed_time = np.load(test["folder"] / "timestamp.npy").astype(np.int64)
        feed_user = np.zeros(test["feeds"], dtype=np.int64)
        feed_user[test["feed"]] = test["user"]
        order = np.lexsort((feed_time, feed_user))
        last = order[np.r_[feed_user[order][1:] != feed_user[order][:-1], True]]
        last_day = (feed_time[last] + 3 * 3600) // DAY
        first_day = (feed_time.min() + 3 * 3600) // DAY
        counts = np.bincount(last_day - first_day, minlength=4)
        assert len(counts) == 4, counts
        role_share = np.r_[0.0, 0.0, counts].astype(np.float64)
    role_share /= role_share.sum()
    click.echo(f"role shares {np.round(role_share, 3).tolist()}")
    stem = "futurept" if role_source == "test-last" else "futurepr" if reference_feeds else "futurep"
    for name, source in ((f"{stem}.npy", "future.npy"), (f"{stem}-valonly.npy", "future-valonly.npy")) if seed == 0 else ():
        for part in (val, test):
            if (part["folder"] / source).exists():
                shutil.copyfile(part["folder"] / source, part["folder"] / name)

    train = future_f5.load("train", size)
    rng = np.random.default_rng(seed)
    share = future_f5.SHARE * 1_182_775 / train["feeds"]
    chosen = rng.random(train["feeds"]) < share
    day_of_row = (train["time"] + 3 * 3600) // DAY
    feed_day = np.zeros(train["feeds"], dtype=np.int64)
    feed_day[train["feed"]] = day_of_row
    if reference_feeds:  # FR4 (27.11): only randomized feeds as reference, at the usual density per day
        randomized = np.load(reference_feeds) > reference_threshold
        assert len(randomized) == train["feeds"], "FR4: --reference-feeds must follow the train cache feed order"
        picked = np.zeros(train["feeds"], dtype=bool)
        for day in np.unique(feed_day):
            on_day = feed_day == day
            target, pool = int(chosen[on_day].sum()), np.flatnonzero(on_day & randomized)
            take = pool if len(pool) <= target else rng.choice(pool, target, replace=False)
            picked[take] = True
            click.echo(f"FR4 day {day}: reference {len(take)} randomized feeds (usual {target}, randomized available {len(pool)})")
        chosen = picked
    role = ROLES[rng.choice(len(ROLES), train["feeds"], p=role_share)]
    start = feed_day - role
    result = np.zeros((len(train["item"]), 8), dtype=np.float16)
    ref_rows = chosen[train["feed"]]
    for block in np.unique(start):
        query_feeds = start == block
        rows = query_feeds[train["feed"]]
        if not rows.any():
            continue
        reference_rows = ref_rows & np.isin(day_of_row, block + FULL)
        reference = {name: train[name][reference_rows] for name in ("item", "time", "user", "f5")}
        if not reference_rows.any():
            continue  # no reference at all: every input stays 0, as for an item never shown to others
        query = {name: train[name][rows] for name in ("item", "time", "user", "f5")}
        result[rows] = future_f5.chunked(query, reference).astype(np.float16)
    output = f"{stem}.npy" if seed == 0 else f"{stem}-r{seed}.npy"
    with open(train["folder"] / f"{output}.partial", "wb") as file:  # a run starting meanwhile must not map a half-written .npy
        np.save(file, result)
    (train["folder"] / f"{output}.partial").replace(train["folder"] / output)
    if horizon:
        end = (start + 8) * DAY - 3 * 3600  # the end of the 8-day block, Moscow midnight
        days = np.clip((end[train["feed"]] - train["time"]) / DAY, 0, 8)
        np.save(train["folder"] / "futureq.npy", np.concatenate([result, np.log1p(days)[:, None].astype(np.float16)], axis=1))
        end_test, end_val = int(test["time"].max()), int(val["time"].max())
        for part, name, source, stop in ((val, "futureq.npy", "future.npy", end_test), (test, "futureq.npy", "future.npy", end_test), (val, "futureq-valonly.npy", "future-valonly.npy", end_val)):
            base = np.load(part["folder"] / source)
            column = np.log1p(np.clip((stop - part["time"]) / DAY, 0, 8))[:, None].astype(np.float16)
            np.save(part["folder"] / name, np.concatenate([base, column], axis=1))
            click.echo(f"{part['folder'].name} {name}: days to the end median {np.expm1(np.median(column)):.2f}")
        click.echo(f"train {size}: days to the block end median {np.median(days):.2f}")
    values = result.astype(np.float32)
    click.echo(f"train {size}: later show {np.mean(values[:, 0] > 0):.1%}, earlier {np.mean(values[:, 3] > 0):.1%}, "
               f"days to later median {np.expm1(np.median(values[values[:, 0] > 0, 2])):.2f}, other shows mean log {values[:, 7].mean():.2f}")


if __name__ == "__main__":
    main()
