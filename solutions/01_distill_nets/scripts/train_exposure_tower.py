"""Exposure two-tower model (2026-11-14): learn item vectors that predict WHICH users Avito's system shows an
item to, from the candidate lists of all feeds of all splits (label-free; Avito sees all interactions, so its targeting
carries collaborative knowledge about items that are cold in our histories).

  user tower   g(u) = MLP(unit feed user embedding, 128 -> hidden -> dim)
  item tower   h(i) = E_id[i] + W content(i)        (content = the split's int8 content embedding of the item, unit length)
               the ID part E_id learns what the content projection does NOT explain = the collaborative residual
  loss         in-batch sampled softmax over the batch's items with logQ correction (q = exposure frequency), duplicates
               of the positive item masked; items with < --min-count exposures share one "rare" row
Outputs in --out (model-directory layout of build_item2vec.py, so scripts/build_i2v_tables.py turns them into --i2v-dir
tables): id/items.npy + id/vectors.npy (the ID part, float16), full/items.npy + full/vectors.npy (h = ID + content part),
user_tower.pt (g) and run.json. Optional --score-dir writes per split <split>_x.npy = one per-candidate column
cos(g(u), h(i)) in the train_nn.py --xfeat-dir layout (rare items: shared ID row + their own content).

    python -I scripts/train_exposure_tower.py --split data/compact/train_000_063 ... --split data/compact/val \
        --split data/compact/test --out runs/exptower [--dim 64] [--epochs 2] [--batch 8192] [--min-count 3] \
        [--device cuda] [--score-dir runs/exptower_x]
"""
import json
import time
from pathlib import Path

import click
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)


class Towers(nn.Module):
    def __init__(self, n_items: int, dim: int, hidden: int, content_dim: int = 128):
        super().__init__()
        self.user = nn.Sequential(nn.Linear(128, hidden), nn.GELU(), nn.Linear(hidden, dim))
        self.content = nn.Linear(content_dim, dim)
        self.item_id = nn.Embedding(n_items + 1, dim, sparse=True)  # last row = rare items; sparse grads -> SparseAdam
        nn.init.normal_(self.item_id.weight, std=0.01)

    def items(self, idx: torch.Tensor, content: torch.Tensor) -> torch.Tensor:
        return self.item_id(idx) + self.content(content)


def load_corpus(splits: list[str], min_count: int):
    """Global arrays over all splits: per row the ID row (frequent items: own row, items with < min_count exposures: the
    shared last row) and the CONTENT row (every item has its own: the latest snapshot over the splits), the global feed
    index per row, the unit user embedding per feed and the int8 content table."""
    items_rows, feed_rows, users, contents = [], [], [], []
    feed_base = 0
    for path in splits:
        off = np.load(f"{path}/cand_off.npy")
        it = np.load(f"{path}/cand_item.npy").astype(np.int64)
        ce = np.load(f"{path}/cand_emb.npy"); emb = np.load(f"{path}/emb.npy", mmap_mode="r")
        items_rows.append(it)
        feed_rows.append((np.repeat(np.arange(len(off) - 1), np.diff(off)) + feed_base).astype(np.int64))
        users.append(unit(np.load(f"{path}/user_emb.npy", mmap_mode="r")).astype(np.float16))
        u, first = np.unique(it, return_index=True)
        contents.append((u, np.asarray(emb[ce[first]])))
        feed_base += len(off) - 1
    item_all = np.concatenate(items_rows); feed_all = np.concatenate(feed_rows); user_all = np.concatenate(users)
    vocab_all, counts = np.unique(item_all, return_counts=True)
    content = np.zeros((len(vocab_all), 128), np.int8)
    for u, vec in contents:  # later splits win (newer snapshots of the listing)
        content[np.searchsorted(vocab_all, u)] = vec
    cidx = np.searchsorted(vocab_all, item_all).astype(np.int64)        # content row per row
    frequent = counts >= min_count
    vocab_k = vocab_all[frequent]
    id_of = np.where(frequent, np.cumsum(frequent) - 1, len(vocab_k))  # vocab_all position -> ID row
    idx = id_of[cidx].astype(np.int64)
    freq = np.bincount(idx, minlength=len(vocab_k) + 1).astype(np.float64)
    content_k = content[frequent]                                      # content of the frequent items (for the outputs)
    return vocab_k, idx, cidx, feed_all, user_all, content, content_k, freq


@click.command()
@click.option("--split", "splits", multiple=True, required=True)
@click.option("--out", required=True, type=click.Path(path_type=Path))
@click.option("--dim", default=64, show_default=True)
@click.option("--hidden", default=256, show_default=True)
@click.option("--epochs", default=2.0, show_default=True)
@click.option("--batch", default=8192, show_default=True)
@click.option("--lr", default=1e-3, show_default=True)
@click.option("--temp", default=0.07, show_default=True)
@click.option("--min-count", default=3, show_default=True)
@click.option("--device", default="cuda" if torch.cuda.is_available() else "cpu", show_default=True)
@click.option("--score-dir", default="", help="write <split>_x.npy per split: <g(u), h(i)> / sqrt(dim) per candidate row")
@click.option("--seed", default=0, show_default=True)
@click.option("--folds", default=1, show_default=True, help="K > 1: out-of-fold per-row scores (K models, each without one fold of feeds)")
@click.option("--full-model/--no-full-model", default=True, show_default=True, help="with --folds: also train the all-data model (item vectors)")
def main(splits, out, dim, hidden, epochs, batch, lr, temp, min_count, device, score_dir, seed, folds, full_model):
    t0 = time.time()
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    vocab, idx, cidx, feed, users, content, content_k, freq = load_corpus(list(splits), min_count)
    n_rows, n_items = len(idx), len(vocab)
    print(f"corpus: {n_rows} (feed, item) rows, {len(users)} feeds, {n_items} items with >= {min_count} exposures "
          f"(rows on rare items {np.mean(idx == n_items):.3f}), {time.time() - t0:.0f} s", flush=True)
    dev = torch.device(device)
    U = torch.from_numpy(users).to(dev)                              # float16 feeds x 128
    C = torch.from_numpy(content).to(dev)                            # int8 content rows (every item) x 128
    CK = torch.from_numpy(content_k).to(dev)                         # content of the frequent items, aligned with vocab
    logq = torch.from_numpy(np.log(np.maximum(freq, 1.0) / freq.sum())).float().to(dev)
    IDX = torch.from_numpy(idx.astype(np.int32)).to(dev); FEED = torch.from_numpy(feed.astype(np.int32)).to(dev)
    CIDX = torch.from_numpy(cidx.astype(np.int32)).to(dev)

    def train(rows_ok: np.ndarray, tag: str) -> Towers:
        """A fresh model trained on the given positive rows (global row indices)."""
        model = Towers(n_items, dim, hidden).to(dev)
        dense = [p for n, p in model.named_parameters() if not n.startswith("item_id")]
        opt = torch.optim.Adam(dense, lr=lr); opt_id = torch.optim.SparseAdam(list(model.item_id.parameters()), lr=lr)
        steps = int(epochs * len(rows_ok) / batch)
        KEEP = torch.from_numpy(rows_ok.astype(np.int64)).to(dev)
        gen = torch.Generator(device=dev); gen.manual_seed(seed)
        print(f"[{tag}] training {steps} steps of {batch} on {len(rows_ok)} positive rows", flush=True)
        loss = torch.zeros(())
        for step in range(steps):
            sel = KEEP[torch.randint(0, len(KEEP), (batch,), device=dev, generator=gen)]
            it = IDX[sel].long(); fd = FEED[sel].long(); ct = CIDX[sel].long()
            gu = F.normalize(model.user(U[fd].float()), dim=-1)
            hi = F.normalize(model.items(it, F.normalize(C[ct].float(), dim=-1)), dim=-1)
            logits = gu @ hi.T / temp - logq[it][None, :]
            same = it[None, :] == it[:, None]                         # the same item elsewhere in the batch
            eye = torch.eye(len(it), dtype=torch.bool, device=dev)
            logits = logits.masked_fill(same & ~eye, -1e4)
            loss = F.cross_entropy(logits, torch.arange(len(it), device=dev))
            opt.zero_grad(set_to_none=True); opt_id.zero_grad(set_to_none=True)
            loss.backward(); opt.step(); opt_id.step()
            if step % max(steps // 20, 1) == 0 or step == steps - 1:
                with torch.no_grad():
                    acc = (logits.argmax(1) == torch.arange(len(it), device=dev)).float().mean().item()
                print(f"[{tag}] step {step}/{steps}: loss {loss.item():.4f}, in-batch top-1 {acc:.3f}, {time.time() - t0:.0f} s", flush=True)
        model.final_loss = float(loss.item())
        return model

    def score(model: Towers, rows: torch.Tensor) -> np.ndarray:
        outv = np.empty(len(rows), np.float16)
        with torch.no_grad():
            for s in range(0, len(rows), 2_000_000):
                r = rows[s:s + 2_000_000]; it = IDX[r].long(); fd = FEED[r].long(); ct = CIDX[r].long()
                gu = F.normalize(model.user(U[fd].float()), dim=-1)
                hi = F.normalize(model.items(it, F.normalize(C[ct].float(), dim=-1)), dim=-1)
                outv[s:s + 2_000_000] = (gu * hi).sum(-1).cpu().numpy().astype(np.float16)
        return outv

    positives = np.flatnonzero(idx < n_items)                          # rare-bucket rows are not positives
    split_rows = []
    base = 0
    for path in splits:
        n = int(np.load(f"{path}/cand_off.npy")[-1]); split_rows.append((path, base, n)); base += n
    if folds > 1:  # out-of-fold scores: a row is scored by the model that never saw its feed (no self-inclusion)
        fold_of_feed = np.random.default_rng(seed + 1).integers(0, folds, len(users))
        row_fold = fold_of_feed[feed]
        oof = np.empty(n_rows, np.float16)
        for k in range(folds):
            mk = train(positives[row_fold[positives] != k], f"fold {k}")
            rows_k = np.flatnonzero(row_fold == k)
            oof[rows_k] = score(mk, torch.from_numpy(rows_k).to(dev))
            del mk
        sd = Path(score_dir or str(out) + "_oof"); sd.mkdir(parents=True, exist_ok=True)
        for path, b, n in split_rows:
            np.save(sd / f"{Path(path).name}_x.npy", oof[b:b + n][:, None])
            print(f"OOF scores {Path(path).name}: {n} rows, mean {float(oof[b:b + n].astype(np.float32).mean()):.4f}", flush=True)
        if not full_model:
            return
    model = train(positives, "full")
    out.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        ids = torch.arange(n_items, device=dev)
        vid = model.item_id(ids).float().cpu().numpy()
        full = torch.cat([model.items(ids[s:s + 1_000_000], F.normalize(CK[ids[s:s + 1_000_000]].float(), dim=-1)) for s in range(0, n_items, 1_000_000)]).cpu().numpy()
    for name, vec in (("id", vid), ("full", full)):
        (out / name).mkdir(exist_ok=True)
        np.save(out / name / "items.npy", vocab.astype(np.int64)); np.save(out / name / "vectors.npy", unit(vec).astype(np.float16))
    torch.save(model.user.state_dict(), out / "user_tower.pt")
    (out / "run.json").write_text(json.dumps({"splits": list(splits), "dim": dim, "hidden": hidden, "epochs": epochs, "batch": batch,
                                              "lr": lr, "temp": temp, "min_count": min_count, "items": int(n_items), "rows": int(n_rows),
                                              "folds": folds, "final_loss": model.final_loss}, indent=2) + "\n")
    print(f"saved {out} ({time.time() - t0:.0f} s)", flush=True)
    if score_dir and folds <= 1:
        sd = Path(score_dir); sd.mkdir(parents=True, exist_ok=True)
        for path, b, n in split_rows:
            outv = score(model, torch.arange(b, b + n, device=dev))
            np.save(sd / f"{Path(path).name}_x.npy", outv[:, None])
            print(f"scores {Path(path).name}: {n} rows, mean {float(outv.astype(np.float32).mean()):.4f}", flush=True)


if __name__ == "__main__":
    main()
