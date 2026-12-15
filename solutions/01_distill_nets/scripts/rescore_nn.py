"""Re-score a trained ranker checkpoint (avito.nn) in fp32 on val and test.

    python -I scripts/rescore_nn.py --run runs/nn-09 --out runs/nn-09-fp32
    python -I scripts/rescore_nn.py --run runs/nn-38 --score-split data/compact/train_000_063 --out runs/nn-38-oof
    python -I scripts/rescore_nn.py --run runs/nn-311 --snap-states 6 --skip-test --heldout-randp runs/randp \
        --score-split data/compact/train_000_063 [... all 8 chunks] --out runs/nn-311-ho      (held-out ruler: only those feeds)

Runs before 2026-11-02 scored val/test under bf16 autocast: their logits tie within ~75% of
feeds, so the stored val NDCG (pessimistic ties) is ~0.002 too low and not comparable with
fp32-scored runs. The output dir mirrors a training run (scores, per-feed NDCG, submission).
"""

import hashlib
import json
import time
from pathlib import Path

import click
import numpy as np
import torch

from avito.io import Split
from avito.metric import ndcg_per_feed
from avito.nn import GpuSplit, predict, ranker_from_config
from avito.submit import rank_scores, write_submission


def heldout_feeds(split: Split, randp_dir: str, thr: float) -> np.ndarray:
    """Held-out ruler feeds of a train chunk (bool per feed): P(randomized) from <randp_dir>/<chunk>_randp.npy above thr AND an
    even feed_id - exactly train_nn.py --holdout-randp and runs/proposals/r25_heldout_eval.heldout_feeds."""
    file = Path(randp_dir) / f"{Path(split.path).name}_randp.npy"
    if not file.exists():
        raise click.ClickException(f"held-out ruler: {file} is missing")
    prob = np.load(file)
    feed_id = np.asarray(split.feed_id).astype(np.int64)
    if len(prob) != len(feed_id):
        raise click.ClickException(f"{randp_dir}/{Path(split.path).name}_randp.npy: {len(prob)} values for {len(feed_id)} feeds")
    return (prob > thr) & (feed_id % 2 == 0)


class FeedSubset:
    """A GpuSplit restricted to some of its feeds (--heldout-randp): batches() yields only those feeds and batch() renumbers
    batch["rows"] into the subset's own row space (its feeds' rows back to back, in feed order), so predict() and score() work
    unchanged and return exactly those rows; every feed's inputs come from the full split's GpuSplit.batch. `rows` = the chunk
    row of every subset row."""

    def __init__(self, data: GpuSplit, feeds: np.ndarray):
        off = data.cand_off
        off = (off.cpu().numpy() if torch.is_tensor(off) else np.asarray(off)).astype(np.int64)
        feeds = np.asarray(feeds, dtype=np.int64)
        sizes = off[feeds + 1] - off[feeds]
        self.data, self.device, self.n_feeds = data, data.device, len(feeds)
        self.feeds = torch.from_numpy(feeds)
        self.cand_off = np.r_[0, np.cumsum(sizes)].astype(np.int64)
        self.rows = np.arange(int(self.cand_off[-1]), dtype=np.int64) + np.repeat(off[feeds] - self.cand_off[:-1], sizes)
        shift = np.zeros(len(off) - 1, np.int64)
        shift[feeds] = self.cand_off[:-1] - off[feeds]
        self.shift = torch.from_numpy(shift).to(data.device)

    def batches(self, batch_size: int, shuffle: bool, generator: torch.Generator | None = None, window: int = 64, feeds=None):
        if feeds is not None:
            raise ValueError("FeedSubset.batches: the subset is fixed")
        return self.data.batches(batch_size, shuffle, generator, window, feeds=self.feeds)

    def batch(self, feeds: torch.Tensor) -> dict[str, torch.Tensor]:
        out = self.data.batch(feeds)
        out["rows"] = torch.where(out["cand_mask"], out["rows"] + self.shift[feeds.to(self.device)][:, None], 0)
        return out


@click.command()
@click.option("--run", "run_dir", type=click.Path(path_type=Path, exists=True), required=True)
@click.option("--val", "val_path", default="data/compact/val", show_default=True)
@click.option("--test", "test_path", default="data/compact/test", show_default=True)
@click.option("--sample", default="sample_submission.parquet", show_default=True)
@click.option("--out", type=click.Path(path_type=Path), required=True)
@click.option("--batch-size", default=256, show_default=True)
@click.option("--device", default="cuda", show_default=True)
@click.option("--tta", default=0, show_default=True,
              help="average this many passes with random history masks (models trained with --hist-mask)")
@click.option("--tta-rate", default=0.15, show_default=True)
@click.option("--snap-states", "snap_k", default=0, show_default=True,
              help="score with the last K saved snapshot weights (<run>/snap_states.pt) and average their within-feed z-scores "
                   "(the honest snapshot; combine with --mc-dropout for MC passes per state)")
@click.option("--mc-dropout", "mc", default=0, show_default=True,
              help="mean of this many passes with dropout on (train mode, no nuisance terms) instead of one eval pass")
@click.option("--checkpoint", default="", show_default=True,
              help="score this state dict instead of <run>/model.pt (e.g. <run>/model_swa.pt from scripts/swa_states.py)")
@click.option("--skip-test", is_flag=True, help="val only")
@click.option("--score-split", "extra_splits", multiple=True, type=click.Path(path_type=Path, exists=True),
              help="also score these splits (e.g. a held-out train chunk for a stacker): <out>/<name>_scores.npy")
@click.option("--xfeat-dir", "xfeat_override", default="", help="read the --xfeat-dir columns from this dir instead of the run's own "
                                                                 "(e.g. a dense-future val diagnostic); same column layout required")
@click.option("--i2v-dir", "i2v_override", default="",
              help="item-vector tables for students trained with --i2v-dir (default: the run's own i2v_dir from run.json)")
@click.option("--future-dir", type=click.Path(path_type=Path, exists=True),
              help="privileged teacher: future events of the --score-split train chunks (scripts/build_future.py)")
@click.option("--heldout-randp", "heldout_randp", default="", show_default=True,
              help="held-out ruler (2026-11-16): score ONLY the held-out feeds of the --score-split train chunks (P(randomized) from "
                   "<dir>/<chunk>_randp.npy above --heldout-thr and an even feed_id = train_nn.py --holdout-randp) and write "
                   "<out>/<chunk>_ho_scores.npy (float32, their rows in row order) + <chunk>_ho_rows.npy (int64 chunk rows) instead of "
                   "<chunk>_scores.npy; works with --snap-states (z-mean within feed, as for full splits)")
@click.option("--heldout-thr", "heldout_thr", default=0.5, show_default=True, help="(with --heldout-randp) the P(randomized) threshold")
def main(run_dir, val_path, test_path, sample, out: Path, batch_size, device, tta, tta_rate, snap_k, mc, checkpoint, skip_test,
         extra_splits, xfeat_override, i2v_override, future_dir, heldout_randp, heldout_thr):
    if heldout_randp and not extra_splits:
        raise click.ClickException("--heldout-randp needs --score-split (the train chunks)")
    if out.exists():
        raise click.ClickException(f"{out} exists")
    started = time.time()
    device = torch.device(device)
    config = json.loads((run_dir / "run.json").read_text())
    model = ranker_from_config(config).to(device)
    state = torch.load(Path(checkpoint) if checkpoint else run_dir / "model.pt", weights_only=True, map_location=device)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or set(missing) - {"leak_bias"}:  # checkpoints older than the leak bias lack only that
        raise RuntimeError(f"checkpoint mismatch: missing {missing}, unexpected {unexpected}")
    inputs = {"collab": config.get("collab", False), "v2": config.get("v2", False), "pop3": config.get("pop3") or "",
              "knrm": config.get("knrm", False), "dup_types": config.get("dup_types", False),
              "pop_c1": config.get("pop_c1", False),
              "hist_age_dir": config.get("hist_age_dir") or None,
              "i2v_dir": (i2v_override or config.get("i2v_dir") or None) if config.get("i2v") else None,
              **({"xfeat_dir": xfeat_override or config["xfeat_dir"]} if config.get("xfeat_dir") else {}),
              **({"i2v_cos": config["i2v_cos"]} if config.get("i2v_cos") else {}),
              **({"i2v_hcos": config["i2v_hcos"]} if config.get("i2v_hcos") else {}),
              **({"i2v_fill": config["i2v_fill"]} if config.get("i2v_fill") else {}),
              **({"i2v_loo": config["i2v_loo"]} if config.get("i2v_loo") else {})}

    def predict_mc(data: GpuSplit) -> np.ndarray:
        """Mean of `mc` forward passes in train mode (dropout on; the ranking path never reads labels)."""
        model.train()
        total = torch.zeros(int(data.cand_off[-1]), device=data.device)
        with torch.no_grad():
            for seed in range(mc):
                torch.manual_seed(1000 + seed)
                for feeds in data.batches(batch_size, shuffle=False):
                    batch = data.batch(feeds)
                    logits = model(batch, nuisance=False).float()
                    total[batch["rows"][batch["cand_mask"]]] += logits[batch["cand_mask"]] / mc
        model.eval()
        return total.cpu().numpy()

    snap_states = torch.load(run_dir / "snap_states.pt", map_location=device, weights_only=True)[-snap_k:] if snap_k else []

    def score(data: GpuSplit) -> np.ndarray:
        """Plain fp32 scores, the mean of `tta` passes with random history masks, or the MC-dropout mean; with
        --snap-states the within-feed z-mean of that over the snapshot weights."""
        if snap_states:
            off = data.cand_off  # a device tensor with --fast GpuSplit on CUDA (np.asarray works only on the CPU)
            off = off.cpu().numpy() if torch.is_tensor(off) else np.asarray(off)
            counts = np.diff(off); feed = np.repeat(np.arange(len(counts)), counts)
            total = np.zeros(int(off[-1]))
            for state in snap_states:
                model.load_state_dict(state)
                x = (predict_mc(data) if mc else predict(model, data, batch_size)).astype(np.float64)
                c = x - (np.bincount(feed, x) / counts)[feed]
                total += c / (np.sqrt(np.bincount(feed, c ** 2) / counts)[feed] + 1e-6)
            return (total / len(snap_states)).astype(np.float32)
        if mc:
            return predict_mc(data)
        if not tta:
            return predict(model, data, batch_size)
        model.tta_mask = tta_rate
        passes = []
        for seed in range(tta):
            torch.manual_seed(seed)
            passes.append(predict(model, data, batch_size))
        model.tta_mask = 0.0
        return np.mean(passes, axis=0)

    val_split = Split(val_path)
    val_scores = score(GpuSplit(val_split, device, **inputs))
    val_off, target = np.asarray(val_split.cand_off), np.asarray(val_split.cand_target)
    per_feed = ndcg_per_feed(val_off, target, val_scores)
    stored_path = run_dir / "val_scores.npy"  # missing for runs that died before scoring (only model.pt was saved)
    stored = ndcg_per_feed(val_off, target, np.load(stored_path)).mean() if stored_path.exists() else float("nan")
    odd = np.arange(val_split.n_feeds) % 2 == 1
    print(f"{run_dir.name}: val fp32 {per_feed.mean():.5f} (val_b {per_feed[odd].mean():.5f}), stored {stored:.5f}",
          flush=True)

    out.mkdir(parents=True)
    np.save(out / "val_scores.npy", val_scores)
    np.save(out / "val_ndcg_per_feed.npy", per_feed)
    if not skip_test:
        test_split = Split(test_path)
        test_scores = score(GpuSplit(test_split, device, **inputs))
        np.save(out / "test_scores.npy", test_scores)
        test_off = np.asarray(test_split.cand_off)
        write_submission(
            np.repeat(np.asarray(test_split.feed_id), np.diff(test_off)), np.asarray(test_split.cand_item),
            rank_scores(test_off, test_scores), out / "submission.parquet", Path(sample),
        )
    heldout = {}
    for path in extra_splits:
        data = GpuSplit(Split(path), device, **inputs, future_dir=future_dir)
        if heldout_randp:  # held-out ruler: only the feeds that --holdout-randp students never trained on
            split = Split(path)
            held = heldout_feeds(split, heldout_randp, heldout_thr)
            subset = FeedSubset(data, np.flatnonzero(held))
            np.save(out / f"{path.name}_ho_rows.npy", subset.rows)
            np.save(out / f"{path.name}_ho_scores.npy", score(subset))
            ids = np.asarray(split.feed_id).astype("<i8")[held]
            heldout[path.name] = {"feeds": int(held.sum()), "of": int(split.n_feeds), "rows": len(subset.rows),
                                  "sha1": hashlib.sha1(ids.tobytes()).hexdigest()}
            print(f"{path.name}: held-out feeds {heldout[path.name]['feeds']} of {split.n_feeds}, rows {len(subset.rows)}", flush=True)
            del subset
        else:
            np.save(out / f"{path.name}_scores.npy", score(data))
        del data
        torch.cuda.empty_cache()
    report = {"base_run": str(run_dir), "val": per_feed.mean(), "val_b": per_feed[odd].mean(), "stored_val": stored,
              "tta": tta, "tta_rate": tta_rate, "mc_dropout": mc, "snap_states": snap_k, "checkpoint": checkpoint or "model.pt", "score_splits": [str(p) for p in extra_splits],
              **({"heldout_randp": heldout_randp, "heldout_thr": heldout_thr, "heldout_chunks": heldout} if heldout_randp else {}),
              "minutes": round((time.time() - started) / 60, 1)}
    (out / "run.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
