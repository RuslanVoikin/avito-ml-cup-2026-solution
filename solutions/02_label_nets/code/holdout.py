"""Second witness for small effects: the train days a `stale` model never saw (17-19.09).

    python holdout.py predict nn-M-e8-stale-collab nn-M-e8-stale-collab3
    python holdout.py compare -b nn-M-e8-stale-collab -n nn-M-e8-stale-collab3

Val has 14.4 thousand feeds, so a paired difference on one seed is known to about +-0.0008. The held-out train days
of set M have about 290 thousand feeds, which gives +-0.0002. The candidates there are in production order and of
the production composition, unlike val and test, so this is a second opinion on a signal, not a replacement for val.

`predict` writes runs/<name>/holdout.parquet (feed_id, ndcg, day) for runs trained with --mode stale.
The standard error treats feeds as independent (user ids are not in the nn cache), so it is slightly optimistic.
"""

import gc

import click
import numpy as np
import polars as pl
import torch

import item_stats
import train_nn
import validation


def held_out_table(model, split, tokens: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Per-feed NDCG on the held-out train days (feed_id, ndcg, day) and the scored rows (feed_id, score, target, row).
    Used by `predict` below and by train_nn.py at the end of a `stale` run (same code, no second load of the cache)."""
    feeds = np.flatnonzero(split.timestamp >= validation.TRAIN_CUTOFFS["stale"])
    was_training = model.training
    model.eval()
    scores = torch.zeros(len(split.item_id), device="cuda")
    with torch.inference_mode():
        for batch in split.stream(split.batches(feeds, tokens, 1024, shuffle=False)):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(batch)
            scores[batch["rows"][batch["mask"]]] = logits.float()[batch["mask"]]
    model.train(was_training)
    inside = np.zeros(len(split.sizes), dtype=bool)
    inside[feeds] = True
    rows = np.flatnonzero(np.repeat(inside, split.sizes))
    target = split.data["target"].cpu().numpy()
    frame = pl.DataFrame({"feed_id": np.repeat(split.feed_id[feeds], split.sizes[feeds]), "score": scores.double().cpu().numpy()[rows], "target": target[rows], "row": rows})
    table = validation.ndcg_per_feed(frame).join(pl.DataFrame({"feed_id": split.feed_id[feeds], "day": item_stats.day_of(split.timestamp[feeds])}), on="feed_id").sort("feed_id")
    return table, frame


@click.group()
def main():
    pass


@main.command()
@click.argument("names", nargs=-1, required=True)
@click.option("--scores", "keep_scores", is_flag=True, help="Also write holdout-scores.parquet (feed_id, item_id, score, target) for signal probes.")
def predict(names, keep_scores):
    raw = None
    for name in names:
        folder = train_nn.RUNS / name
        done = folder / "holdout.parquet"
        if done.exists() and done.stat().st_mtime >= (folder / "model.pt").stat().st_mtime and not keep_scores:  # written by train_nn.py itself
            click.echo(f"{name}: held-out train days, {pl.read_parquet(done).height} feeds, NDCG {pl.read_parquet(done)['ndcg'].mean():.5f} (computed during training)")
            continue
        saved = torch.load(folder / "model.pt", map_location="cuda")
        config = saved["config"]
        train_nn.FUTURE_VARIANT = config.get("future_variant", "")
        train_nn.OWN_SIZE = config.get("own_size", False)  # OS1
        train_nn.SIZE_POS = config.get("size_pos", False)  # SP1
        train_nn.NEIGH_SOURCE = config.get("neighbour_source", "neigh")
        train_nn.EXTRA_COLUMNS = config.get("extra_columns", "")
        train_nn.PLE_BINS, train_nn.PLE_DIM = config.get("ple_bins", 16), config.get("ple_dim", 8)
        train_nn.HOST_TABLE = config.get("host_table", False)
        train_nn.FAST_PAIRS = config.get("fast_pairs", False)
        train_nn.HISTORY_BUCKETS = config.get("history_buckets", 0)
        train_nn.HISTORY_STATS = config.get("history_stats", False)
        train_nn.HISTORY_F = config.get("history_f", False)  # HF1
        assert config["mode"] == "stale", f"{name}: the model has seen the held-out days"
        if raw is None:
            size = config["size"]
            raw = train_nn.prepare("train", size)
        assert config["size"] == size
        split = train_nn.Split("train", dict(raw), host=True, cached_summary=train_nn.cache_folder("train", size) if config.get("cached_summary") else None,
                               item_stats=config.get("item_stats", 0), mask_missing=config.get("mask_missing", False), collab=config.get("collab", ""), item_memory=bool(config.get("item_memory", 0)), neighbours=config.get("neighbour_items", False), clusters=config.get("clusters", 0), future=config.get("future", False), future_extra=config.get("future_extra", False))
        if config.get("regime_flag"):  # REV3: RG1 models read the RP4 posterior on train (train_nn main does the same)
            assert size == "M" and np.array_equal(np.load(train_nn.cache_folder("train", "M") / "feed_id.npy"), split.feed_id)
            split.data["regime"] = torch.from_numpy(np.load(train_nn.RANDOM_POSTERIOR).astype(np.float32)).to(split.store)
        model = train_nn.build(config).cuda()
        problems = model.load_state_dict(saved["state_dict"], strict=False)
        assert not problems.unexpected_keys and set(problems.missing_keys) <= {"edges"}, problems  # "edges" (f-bins) is absent in older checkpoints and unused there
        table, frame = held_out_table(model, split, config["tokens"])
        table.write_parquet(folder / "holdout.parquet")
        if keep_scores:
            frame.with_columns(pl.Series("item_id", split.item_id[frame["row"].to_numpy()]), pl.col("score").cast(pl.Float32), pl.col("target").cast(pl.Int8)).drop("row").write_parquet(folder / "holdout-scores.parquet")
        click.echo(f"{name}: held-out train days, {table.height} feeds, NDCG {table['ndcg'].mean():.5f}")
        del split, model
        gc.collect()
        torch.cuda.empty_cache()


def seed_mean(names: tuple[str, ...]) -> pl.DataFrame:
    tables = [pl.read_parquet(train_nn.RUNS / name / "holdout.parquet") for name in names]
    assert all((table["feed_id"] == tables[0]["feed_id"]).all() for table in tables)
    return tables[0].with_columns(pl.Series("ndcg", np.mean([table["ndcg"].to_numpy() for table in tables], axis=0)))


@main.command()
@click.option("--base", "-b", multiple=True, required=True)
@click.option("--new", "-n", multiple=True, required=True)
def compare(base, new):
    old, fresh = seed_mean(base), seed_mean(new)
    assert old.height == fresh.height and (old["feed_id"] == fresh["feed_id"]).all(), "base and new cover different held-out feeds"  # REV3
    delta = fresh["ndcg"].to_numpy() - old["ndcg"].to_numpy()
    line = lambda title, values: click.echo(f"{title:<22} {values.mean():+.5f} ± {values.std(ddof=1) / np.sqrt(len(values)):.5f}   feeds {len(values)}")
    click.echo(f"held-out train days: base {old['ndcg'].mean():.5f} ({len(base)} runs)   new {fresh['ndcg'].mean():.5f} ({len(new)} runs)")
    line("all", delta)
    days = fresh["day"].to_numpy()
    for day in np.unique(days):
        line(f"day index {day}", delta[days == day])
    click.echo(f"z = {delta.mean() / (delta.std(ddof=1) / np.sqrt(len(delta))):+.2f}")


if __name__ == "__main__":
    main()
