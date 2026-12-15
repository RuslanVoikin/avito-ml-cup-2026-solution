"""Fine-tune a trained network on val labels, out of fold; write OOF val predictions and a test submission.

    python finetune_val.py --name nn-L-e8-ft --init nn-L-e8

Five fixed user folds from validation.val_feeds(): each fold is scored by a model fine-tuned on the
other four, so runs/<name>/val.parquet is an honest OOF file for validation.py. The submission comes
from the same recipe fine-tuned on the whole val.
"""

import json
import time

import click
import numpy as np
import polars as pl
import torch
from torch import nn

import repro
import train_nn
import validation


def configure(config):
    """Module settings of train_nn for this checkpoint (as holdout.py / teacher.py do)."""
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


def val_split(config, split="val"):
    """FT1 (23.11): val built with the inputs of the checkpoint; a `stale` checkpoint gets the -stale val columns, as in its
    own measurement."""
    data = train_nn.prepare(split, None)
    if split == "val" and config["mode"] == "stale":
        names = ["stats", config.get("collab", "")] + [c for c in config.get("extra_columns", "").split(",") if c]
        for name in names:
            if name and f"{name}-stale" in data:
                data[name] = data[f"{name}-stale"]
    return train_nn.Split(split, data, cached_summary=train_nn.cache_folder(split, None) if config.get("cached_summary") else None, item_stats=config.get("item_stats", 0),
                          mask_missing=config.get("mask_missing", False), collab=config.get("collab", ""), item_memory=bool(config.get("item_memory", 0)),
                          neighbours=config.get("neighbour_items", False), clusters=config.get("clusters", 0), future=config.get("future", False), future_extra=config.get("future_extra", False))


def tune(saved, val, feeds, epochs, learning_rate, tokens, seed):
    config = saved["config"]
    torch.manual_seed(seed)
    model = train_nn.build(config).cuda()
    problems = model.load_state_dict(saved["state_dict"], strict=False)
    assert not problems.unexpected_keys and set(problems.missing_keys) <= {"edges"}, problems
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=config["weight_decay"])
    generator = np.random.default_rng(seed)
    batches = [batch for _ in range(epochs) for batch in val.batches(feeds, tokens, 512, True, generator)]
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1 - step / len(batches))
    model.train()
    for batch in val.stream(batches):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(batch)
        loss = train_nn.loss_function(config["loss"], logits, batch)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
    return model


@click.command()
@click.option("--name", required=True)
@click.option("--init", required=True, help="Run folder with model.pt.")
@click.option("--epochs", default=3)
@click.option("--learning-rate", default=1e-4)
@click.option("--tokens", default=24000)
@click.option("--seed", default=1)
@click.option("--test/--no-test", default=True)
def main(name, init, epochs, learning_rate, tokens, seed, test):
    output = train_nn.RUNS / name
    if output.exists():
        raise FileExistsError(output)
    captured = repro.capture(inputs=[train_nn.RUNS / init / "model.pt"], folders=[train_nn.cache_folder("val", None), train_nn.cache_folder("test", None)])  # REP2
    saved = torch.load(train_nn.RUNS / init / "model.pt", map_location="cuda")
    configure(saved["config"])
    val = val_split(saved["config"])
    folds = pl.DataFrame({"feed_id": val.feed_id}).join(validation.val_feeds().select("feed_id", "fold"), on="feed_id", how="left")["fold"].to_numpy()
    started = time.time()
    scores = np.zeros(len(val.item_id))
    candidate_fold = np.repeat(folds, val.sizes)
    for fold in range(validation.N_FOLDS):
        model = tune(saved, val, np.flatnonzero(folds != fold), epochs, learning_rate, tokens, seed)
        predicted = train_nn.predict(model, val, saved["config"]["tokens"])
        scores[candidate_fold == fold] = predicted[candidate_fold == fold]
    scored = pl.DataFrame({"feed_id": np.repeat(val.feed_id, val.sizes), "item_id": val.item_id, "score": scores})
    target = pl.Series("target", val.data["target"].cpu().numpy())
    ndcg = validation.scored_ndcg(scored.with_columns(target))
    output.mkdir(parents=True)
    scored.write_parquet(output / "val.parquet")
    if test:
        model = tune(saved, val, np.arange(len(folds)), epochs, learning_rate, tokens, seed)
        torch.save({"state_dict": model.state_dict(), "config": saved["config"]}, output / "model.pt")
        tested = val_split(saved["config"], "test")
        submission = pl.DataFrame({"feed_id": np.repeat(tested.feed_id, tested.sizes), "item_id": tested.item_id, "score": train_nn.predict(model, tested, saved["config"]["tokens"]).astype(np.float32)})
        submission.write_parquet(output / "submission.parquet", compression="zstd")
    report = dict(name=name, engine="nn-finetune", init=init, epochs=epochs, learning_rate=learning_rate, tokens=tokens, seed=seed, val_ndcg_oof=ndcg, seconds=round(time.time() - started))
    repro.write(output, captured, val_ndcg_oof=ndcg)
    (output / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    click.echo(f"{name}: OOF val NDCG {ndcg:.5f}, {report['seconds']}s -> {output}")


if __name__ == "__main__":
    main()
