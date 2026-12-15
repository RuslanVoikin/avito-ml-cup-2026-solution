"""Fine-tune a trained ranker on val folds: shuffled feeds give test-like labels.

    python -I scripts/finetune_val.py --run runs/nn-01 --out runs/nn-01-ft

For each fold of val feeds the checkpoint is trained on the other folds (no position
bias) and scores the held-out fold and test after every epoch. The epoch count with
the best out-of-fold NDCG is kept; its test scores are averaged over folds.

With --teacher (a run dir with test_scores.npy, e.g. a blend) test feeds join training
with soft pseudo-labels softmax(z / T) of the teacher's within-feed z-scores, weighted
by --pl-weight: the student also adapts to the test feeds (shuffled, later in time).
"""

import copy
import json
import time
from pathlib import Path

import click
import numpy as np
import polars as pl
import torch

from avito.io import Split
from avito.metric import ndcg_per_feed, paired_bootstrap
from avito.nn import GpuSplit, listwise_loss, predict, ranker_from_config
from avito.proxy import lb_proxy, lb_weights
from avito.submit import rank_scores, write_submission


def endless(make_batches):
    """Pseudo-label batches without end: a fresh shuffled pass whenever one runs out."""
    while True:
        yield from make_batches()


def soft_labels(feed: np.ndarray, score: np.ndarray, temperature: float) -> np.ndarray:
    """Teacher scores -> within-feed probabilities softmax(z / T) of their z-scores."""
    frame = pl.DataFrame({"feed": feed, "s": score})
    s = pl.col("s")
    z = (s - s.mean().over("feed")) / (s.std().over("feed") + 1e-9) / temperature
    e = (z - z.max().over("feed")).exp()
    return frame.select((e / e.sum().over("feed")).alias("p"))["p"].to_numpy().astype(np.float32)


@click.command()
@click.option("--run", "run_dir", type=click.Path(path_type=Path, exists=True), required=True)
@click.option("--val", "val_path", default="data/compact/val", show_default=True)
@click.option("--test", "test_path", default="data/compact/test", show_default=True)
@click.option("--sample", default="sample_submission.parquet", show_default=True)
@click.option("--out", type=click.Path(path_type=Path), required=True)
@click.option("--folds", default=5, show_default=True)
@click.option("--epochs", default=4, show_default=True)
@click.option("--lr", default=1e-4, show_default=True)
@click.option("--batch-size", default=64, show_default=True)
@click.option("--seed", default=0, show_default=True)
@click.option("--teacher", type=click.Path(path_type=Path, exists=True), help="run dir with test_scores.npy")
@click.option("--pl-weight", default=0.5, show_default=True)
@click.option("--temperature", default=0.5, show_default=True)
@click.option("--device", default="cuda", show_default=True)
@click.option("--amp", type=click.Choice(["bf16", "fp16"]), default="bf16", show_default=True,
              help="autocast dtype; fp16 (with loss scaling) for models trained with SSL in fp16")
def main(run_dir, val_path, test_path, sample, out: Path, folds, epochs, lr, batch_size, seed, teacher, pl_weight,
         temperature, device, amp):
    if out.exists():
        raise click.ClickException(f"{out} exists")
    started = time.time()
    device = torch.device(device)
    config = json.loads((run_dir / "run.json").read_text())
    collab = config.get("collab", False)
    base = ranker_from_config(config).to(device)
    state = torch.load(run_dir / "model.pt", weights_only=True, map_location=device)
    missing, unexpected = base.load_state_dict(state, strict=False)
    if unexpected or set(missing) - {"leak_bias"}:  # checkpoints older than the leak bias lack only that
        raise RuntimeError(f"checkpoint mismatch: missing {missing}, unexpected {unexpected}")

    val_split, test_split = Split(val_path), Split(test_path)
    v2, pop3 = config.get("v2", False), config.get("pop3", "")
    knrm, dup_types = config.get("knrm", False), config.get("dup_types", False)
    pop_c1 = config.get("pop_c1", False)
    val = GpuSplit(val_split, device, collab=collab, v2=v2, pop3=pop3, knrm=knrm, dup_types=dup_types, pop_c1=pop_c1)
    test = GpuSplit(test_split, device, collab=collab, v2=v2, pop3=pop3, knrm=knrm, dup_types=dup_types, pop_c1=pop_c1)
    val_off, target = np.asarray(val_split.cand_off), np.asarray(val_split.cand_target)
    feed_of_row = val_split.feed_index()
    fold = np.random.default_rng(seed).integers(0, folds, val_split.n_feeds)
    base_per_feed = ndcg_per_feed(val_off, target, predict(base, val, 4 * batch_size))
    if teacher is not None:
        test.target = torch.from_numpy(soft_labels(test_split.feed_index(), np.load(teacher / "test_scores.npy"),
                                                   temperature)).to(device)

    oof = np.zeros((epochs, len(target)))
    test_sum = np.zeros((epochs, int(test.cand_off[-1])))
    generator = torch.Generator().manual_seed(seed)
    for k in range(folds):
        amp_dtype = torch.float16 if amp == "fp16" else torch.bfloat16
        model = copy.deepcopy(base)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        scaler = torch.amp.GradScaler("cuda", enabled=amp == "fp16")
        train_feeds = torch.from_numpy(np.flatnonzero(fold != k))
        held_rows = fold[feed_of_row] == k
        for epoch in range(epochs):
            pseudo = endless(lambda: test.batches(batch_size, shuffle=True, generator=generator)) if teacher else None
            for feeds in val.batches(batch_size, shuffle=True, generator=generator, feeds=train_feeds):
                batch = val.batch(feeds)
                with torch.autocast("cuda", dtype=amp_dtype):
                    logits = model(batch)
                loss = listwise_loss(logits, batch["target"])
                if pseudo is not None:  # test feeds outnumber val ones: two pseudo batches per val batch
                    for _ in range(2):
                        test_batch = test.batch(next(pseudo))
                        with torch.autocast("cuda", dtype=amp_dtype):
                            test_logits = model(test_batch)
                        loss = loss + 0.5 * pl_weight * listwise_loss(test_logits, test_batch["target"])
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            oof[epoch, held_rows] = predict(model, val, 4 * batch_size)[held_rows]
            test_sum[epoch] += predict(model, test, 4 * batch_size)
        print(f"fold {k} done ({time.time() - started:.0f}s)", flush=True)

    weights = lb_weights(val_split, test_split)
    odd = np.arange(val_split.n_feeds) % 2 == 1
    history = []
    for epoch in range(epochs):
        per_feed = ndcg_per_feed(val_off, target, oof[epoch])
        history.append({"epochs": epoch + 1, "val": per_feed.mean(), "val_b": per_feed[odd].mean(),
                        **{f"proxy_{k}": v for k, v in lb_proxy(per_feed, weights).items()}})
        print(json.dumps(history[-1]), flush=True)
    best = int(np.argmax([h["val"] for h in history]))
    per_feed = ndcg_per_feed(val_off, target, oof[best])
    print(f"base model val {base_per_feed.mean():.5f}; fine-tuned ({best + 1} epochs) {per_feed.mean():.5f};",
          json.dumps(paired_bootstrap(per_feed, base_per_feed)), flush=True)

    out.mkdir(parents=True)
    np.save(out / "val_scores.npy", oof[best])
    np.save(out / "val_ndcg_per_feed.npy", per_feed)
    test_scores = test_sum[best] / folds
    np.save(out / "test_scores.npy", test_scores)
    test_off = np.asarray(test_split.cand_off)
    write_submission(
        np.repeat(np.asarray(test_split.feed_id), np.diff(test_off)), np.asarray(test_split.cand_item),
        rank_scores(test_off, test_scores), out / "submission.parquet", Path(sample),
    )
    report = {"base_run": str(run_dir), "folds": folds, "epochs": epochs, "lr": lr, "batch_size": batch_size,
              "teacher": str(teacher) if teacher else None, "pl_weight": pl_weight, "temperature": temperature,
              "base_val": base_per_feed.mean(), "best_epochs": best + 1, "history": history,
              "minutes": round((time.time() - started) / 60, 1)}
    (out / "run.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
