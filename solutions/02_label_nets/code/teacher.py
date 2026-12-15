"""KD1 (23.11, idea of a public solution write-up): a teacher for distillation from trained M runs.

    python teacher.py score nn-M-e8-stale-b6-au1b srv-M-e8-stale-b7-ctl ...   # runs/<name>/train-scores.npy (float16, every train-M row)
    python teacher.py mean --name teacher7 nn-M-e8-stale-b6-au1b ...         # cache train-M/<name>.npy: mean logit of the runs

The label of a feed is one click among ~100 candidates; near copies of the clicked item that were not clicked are
pushed down as hard as items the user would never open. The mean score of several trained rankers is a graded
relevance of every candidate. A student is trained toward (1 - w) x clicks + w x softmax(teacher) inside the feed
(train_nn.py --teacher <name> --teacher-weight w). The teacher scores are in-sample for its runs (they trained on these
feeds), as in the write-up, where a cross-fitted teacher did no better. Logits are averaged raw: the softmax inside a
feed does not depend on a per-feed shift, so models with different offsets mix correctly.
"""

import gc

import click
import numpy as np
import torch

import train_nn


@click.group()
def main():
    pass


@main.command()
@click.argument("names", nargs=-1, required=True)
def score(names):
    raw = None
    for name in names:
        folder = train_nn.RUNS / name
        out = folder / "train-scores.npy"
        if out.exists():
            click.echo(f"{name}: train scores exist")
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
        assert not problems.unexpected_keys and set(problems.missing_keys) <= {"edges"}, problems
        scores = train_nn.predict(model, split, config["tokens"]).astype(np.float16)
        with open(folder / "train-scores.partial", "wb") as file:
            np.save(file, scores)
        (folder / "train-scores.partial").replace(out)
        click.echo(f"{name}: {len(scores)} train rows scored, mean {scores.astype(np.float32).mean():.3f}")
        del split, model
        gc.collect()
        torch.cuda.empty_cache()


def feed_z(values: np.ndarray, offsets: np.ndarray, chunk_rows: int = 20_000_000) -> tuple[np.ndarray, float]:
    """KD6: per-feed z-score of one run's train scores (rows in cache order, feeds given by offsets).
    Returns the z-scores (float32) and the row-weighted mean in-feed std of the raw scores. Feeds of one candidate get 0.
    Works in chunks of whole feeds so the float64 temporaries stay small for L (247 million rows)."""
    assert len(values) == offsets[-1], (len(values), offsets[-1])
    out = np.empty(len(values), np.float32)
    std_sum, first = 0.0, 0
    while first < len(offsets) - 1:
        last = int(np.searchsorted(offsets, offsets[first] + chunk_rows, side="right")) - 1
        last = max(last, first + 1)
        start, stop = offsets[first], offsets[last]
        sizes = np.diff(offsets[first:last + 1])
        feed = np.repeat(np.arange(len(sizes)), sizes)
        x = values[start:stop].astype(np.float64)
        count = np.maximum(sizes, 1)
        mean = np.bincount(feed, weights=x, minlength=len(sizes)) / count
        centred = x - mean[feed]
        std = np.sqrt(np.bincount(feed, weights=centred * centred, minlength=len(sizes)) / count)
        out[start:stop] = np.where(std[feed] > 1e-6, centred / np.maximum(std[feed], 1e-6), 0.0)
        std_sum += float((std * sizes).sum())
        first = last
    return out, std_sum / len(values)


@main.command()
@click.option("--name", required=True)
@click.option("--size", default="M")
@click.option("--z", "z_mode", type=click.Choice(["off", "scaled", "unit"]), default="off",
              help="KD6: average per-feed z-scores of the runs instead of raw logits, so every seed weighs the same. "
                   "'scaled' multiplies the mean z by the mean in-feed std of the raw scores (keeps the sharpness of the "
                   "raw-logit teacher that KD1 used with temperature 1); 'unit' leaves std 1 inside the feed (an alternative recipe).")
@click.option("--half", is_flag=True, help="KD6: subtract the per-feed mean and store float16 (half the file; the in-feed softmax is unchanged, values near 0 keep fp16 precision).")
@click.argument("names", nargs=-1, required=True)
def mean(name, size, z_mode, half, names):
    folder = train_nn.cache_folder("train", size)
    offsets = np.load(folder / "offsets.npy") if z_mode != "off" else None
    total, stds = None, []
    for run in names:
        values = np.load(train_nn.RUNS / run / "train-scores.npy").astype(np.float32)
        if z_mode != "off":
            values, std = feed_z(values, offsets)
            stds.append(std)
            click.echo(f"  {run}: mean in-feed std of the raw scores {std:.3f}")
        total = values if total is None else total + values
        del values
        gc.collect()
    total /= len(names)
    if z_mode == "scaled":
        total *= float(np.mean(stds))
    if z_mode != "off":
        _, std_after = feed_z(total, offsets)
        click.echo(f"  teacher: mean in-feed std {std_after:.3f} (mode {z_mode})")
    if half:
        offsets = np.load(folder / "offsets.npy") if offsets is None else offsets
        sizes = np.diff(offsets)
        feed_mean = np.add.reduceat(total.astype(np.float64), offsets[:-1][sizes > 0]) / sizes[sizes > 0]
        total -= np.repeat(feed_mean, sizes[sizes > 0]).astype(np.float32)
        click.echo(f"  centred per feed: max abs {np.abs(total).max():.2f}, fp16 step there {np.spacing(np.float16(np.abs(total).max())):.4f}")
    with open(folder / f"{name}.partial", "wb") as file:
        np.save(file, total.astype(np.float16 if half else np.float32))
    (folder / f"{name}.partial").replace(folder / f"{name}.npy")
    click.echo(f"{folder}/{name}.npy: mean of {len(names)} runs, {len(total)} rows, {'float16 centred' if half else 'float32'}")


@main.command("from-val")
@click.option("--name", required=True)
@click.argument("names", nargs=-1, required=True)
def from_val(name, names):
    """TV1 (30.11): the teacher on the val cache rows - the mean raw score of the runs' val.parquet (written by train_nn in
    val cache order; checked here), centred per feed and stored float16 like `mean --half`. The runs must not have seen val
    labels (the ES6 originals behind teacherL8). A sidecar <name>.json records the sources and md5 sums."""
    import json
    import polars as pl
    import repro
    folder = train_nn.cache_folder("val", None)
    feed_id, offsets, item_id = np.load(folder / "feed_id.npy"), np.load(folder / "offsets.npy"), np.load(folder / "item_id.npy")
    rows_feed = np.repeat(feed_id, np.diff(offsets))
    total, sources = None, {}
    for run in names:
        path = train_nn.RUNS / run / "val.parquet"
        frame = pl.read_parquet(path)
        assert np.array_equal(frame["feed_id"].to_numpy(), rows_feed) and np.array_equal(frame["item_id"].to_numpy(), item_id), f"{run}: val.parquet is not in val cache order"
        config = json.loads((train_nn.RUNS / run / "run.json").read_text())
        assert config.get("val_fold", -1) == -1 and not config.get("pseudo"), f"{run}: has seen val labels"
        values = frame["score"].to_numpy().astype(np.float64)
        total = values if total is None else total + values
        sources[run] = repro.md5_of(path)
    total /= len(names)
    sizes = np.diff(offsets)
    keep = sizes > 0
    feed_mean = np.add.reduceat(total, offsets[:-1][keep]) / sizes[keep]
    total -= np.repeat(feed_mean, sizes[keep])
    with open(folder / f"{name}.partial", "wb") as file:
        np.save(file, total.astype(np.float16))
    (folder / f"{name}.partial").replace(folder / f"{name}.npy")
    record = {"command": "teacher.py from-val", "runs": sources, "rows": int(len(total)), "dtype": "float16, centred per feed",
              "md5": repro.md5_of(folder / f"{name}.npy"), "made": __import__("time").strftime("%Y-%m-%d %H:%M:%S %Z")}
    (folder / f"{name}.json.partial").write_text(json.dumps(record, indent=1) + "\n")
    (folder / f"{name}.json.partial").replace(folder / f"{name}.json")
    click.echo(f"{folder}/{name}.npy: mean of {len(names)} val.parquet, {len(total)} rows, max abs {np.abs(total).max():.2f}, md5 {record['md5']}")


if __name__ == "__main__":
    main()
