"""Generative pretraining of behavioural item-ID vectors (GPSD, arXiv 2506.03699: train a causal next-item model with
item-ID embeddings, then FREEZE the ID table in the discriminative ranker — "sparse transfer & sparse freeze").

Corpus as in scripts/build_item2vec.py: one chronological history per user and split (latest feed; anonymous feeds
each once). Items with >= --min-count occurrences get a row of the ID table, the rest share one OOV row and are never
targets. A small causal transformer reads ID + category + event type + source (+ position) embeddings and predicts the
next item with a sampled softmax (the positive against --negatives uniform vocabulary rows shared by the batch, tied
input / output table). The table (V x dim, fp32 on the GPU) is trained with row-wise Adagrad on sparse gradients
(one accumulator per row), the dense part with AdamW.

Writes <out>/items.npy (sorted item ids) + <out>/vectors.npy (float16, unit rows) — the format of runs/i2v_model, so
the per-split tables come from the same table builder (build_i2v_tables.py with the model dir swapped).

    python -I scripts/pretrain_ids.py --split data/compact/train_000_063 ... --split data/compact/test --out runs/gpsd_model
"""
import json
import time
from pathlib import Path

import click
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from avito.io import Split

N_CAT, N_ET, N_ES = 64, 11, 32


def latest_feed_per_user(split: Split) -> np.ndarray:
    user, ts = np.asarray(split.user_id), np.asarray(split.timestamp)
    order = np.lexsort((ts, user))
    last = np.r_[user[order][1:] != user[order][:-1], True]
    keep = np.zeros(len(user), dtype=bool)
    keep[order[last]] = True
    keep |= user == 0
    return np.flatnonzero(keep)


def load_corpus(paths: list[Path], max_len: int) -> tuple[np.ndarray, ...]:
    """Flat chronological event arrays (item, category, type, source) + sequence offsets."""
    items, cats, ets, ess, lens = [], [], [], [], []
    for path in paths:
        split = Split(path)
        off = np.asarray(split.hist_off)
        h_item, h_cat = np.asarray(split.hist_item), np.asarray(split.hist_cat)
        h_et, h_es = np.asarray(split.hist_etype), np.asarray(split.hist_esrc)
        feeds = latest_feed_per_user(split)
        starts, ends = off[feeds], off[feeds + 1]
        ln = ends - starts
        keep = ln >= 2
        starts, ends, ln = starts[keep], ends[keep], ln[keep]
        seg = np.repeat(np.arange(len(ln)), ln)  # newest first in the data -> chronological
        idx = ends[seg] - 1 - (np.arange(int(ln.sum())) - np.repeat(np.cumsum(ln) - ln, ln))
        items.append(h_item[idx].astype(np.int64)); cats.append(h_cat[idx].astype(np.int16))
        ets.append(h_et[idx].astype(np.int16)); ess.append(h_es[idx].astype(np.int16)); lens.append(ln)
        print(json.dumps({"split": path.name, "sequences": int(keep.sum()), "events": int(ln.sum())}), flush=True)
    lens = np.concatenate(lens)
    off = np.r_[0, np.cumsum(lens)]
    return np.concatenate(items), np.concatenate(cats), np.concatenate(ets), np.concatenate(ess), off


class NextItem(nn.Module):
    def __init__(self, dim: int, layers: int, heads: int, max_len: int, dropout: float):
        super().__init__()
        self.cat, self.et, self.es = nn.Embedding(N_CAT, dim), nn.Embedding(N_ET, dim), nn.Embedding(N_ES, dim)
        self.pos = nn.Embedding(max_len, dim)
        layer = nn.TransformerEncoderLayer(dim, heads, 4 * dim, dropout, batch_first=True, norm_first=True,
                                           activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, dim)

    def forward(self, id_vec: torch.Tensor, cat: torch.Tensor, et: torch.Tensor, es: torch.Tensor,
                pad: torch.Tensor) -> torch.Tensor:
        length = id_vec.shape[1]
        x = id_vec + self.cat(cat) + self.et(et) + self.es(es) + self.pos.weight[:length]
        causal = torch.triu(torch.ones(length, length, dtype=torch.bool, device=x.device), 1)
        h = self.encoder(x, mask=causal, src_key_padding_mask=pad)
        return self.out(self.norm(h))


@click.command()
@click.option("--split", "splits", multiple=True, required=True, type=click.Path(path_type=Path, exists=True))
@click.option("--out", type=click.Path(path_type=Path), required=True)
@click.option("--min-count", default=5, show_default=True)
@click.option("--dim", default=64, show_default=True)
@click.option("--layers", default=2, show_default=True)
@click.option("--heads", default=4, show_default=True)
@click.option("--max-len", default=256, show_default=True)
@click.option("--batch", default=256, show_default=True, help="sequences per step")
@click.option("--negatives", default=4096, show_default=True)
@click.option("--temperature", default=0.05, show_default=True, help="cosine logits / T")
@click.option("--epochs", default=2.0, show_default=True)
@click.option("--lr", default=1e-3, show_default=True, help="AdamW, dense part")
@click.option("--emb-lr", default=0.05, show_default=True, help="row-wise Adagrad, ID table")
@click.option("--dropout", default=0.1, show_default=True)
@click.option("--all-action", default=0, show_default=True,
              help="PinnerFormer dense all-action loss: each position also predicts every item of the next K events (0 = off)")
@click.option("--all-action-weight", default=1.0, show_default=True)
@click.option("--init", "init_dir", type=click.Path(path_type=Path), default=None,
              help="start the ID table from an item2vec model dir (items.npy + vectors.npy)")
@click.option("--device", default="cuda", show_default=True)
@click.option("--seed", default=0, show_default=True)
def main(splits, out, min_count, dim, layers, heads, max_len, batch, negatives, temperature, epochs, lr, emb_lr,
         dropout, all_action, all_action_weight, init_dir, device, seed):
    started = time.time()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=False)
    items, cats, ets, ess, off = load_corpus([Path(p) for p in splits], max_len)
    ids, counts = np.unique(items[items > 0], return_counts=True)
    vocab = ids[counts >= min_count]  # sorted
    pos = np.searchsorted(vocab, items)
    row = np.where((pos < len(vocab)) & (vocab[np.minimum(pos, len(vocab) - 1)] == items), pos + 1, 0).astype(np.int32)
    del items, pos
    n_rows = len(vocab) + 1  # row 0 = OOV
    print(json.dumps({"events": int(len(row)), "vocabulary": int(len(vocab)), "covered": round(float((row > 0).mean()), 3),
                      "minutes": round((time.time() - started) / 60, 1)}), flush=True)
    dev = torch.device(device)
    table = torch.randn(n_rows, dim, device=dev) * 0.05
    if init_dir is not None:  # warm start from skip-gram vectors (unit rows) where available
        init_items = np.load(init_dir / "items.npy")
        init_vec = np.load(init_dir / "vectors.npy", mmap_mode="r")
        p = np.searchsorted(init_items, vocab)
        ok = (p < len(init_items)) & (init_items[np.minimum(p, len(init_items) - 1)] == vocab)
        rows_ok = np.flatnonzero(ok)
        for a in range(0, len(rows_ok), 1 << 22):
            r = rows_ok[a:a + (1 << 22)]
            table[torch.from_numpy(r + 1).to(dev)] = torch.from_numpy(np.asarray(init_vec[p[r]], dtype=np.float32)).to(dev)
        print(json.dumps({"init_rows": int(ok.sum())}), flush=True)
    table.requires_grad_(True)
    accum = torch.zeros(n_rows, device=dev)
    model = NextItem(dim, layers, heads, max_len, dropout).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    n_seq = len(off) - 1
    steps = int(epochs * n_seq / batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.02)
    row_t = torch.from_numpy(row)
    cat_t, et_t, es_t = (torch.from_numpy(a) for a in (cats, ets, ess))  # int16, widened per batch
    off_t = torch.from_numpy(off)
    loss_avg, last_log = 0.0, time.time()
    for step in range(steps):
        seqs = torch.from_numpy(rng.integers(0, n_seq, batch))
        length = (off_t[seqs + 1] - off_t[seqs]).clamp(max=max_len)
        tail = off_t[seqs + 1] - length  # the newest max_len events of long histories
        width = int(length.max())
        ar = torch.arange(width)
        valid = ar[None, :] < length[:, None]
        gidx = (tail[:, None] + ar[None, :]).clamp(max=len(row) - 1)
        r = torch.where(valid, row_t[gidx], 0).to(dev, non_blocking=True)
        c = torch.where(valid, cat_t[gidx].long().clamp(0, N_CAT - 1), 0).to(dev)
        e = torch.where(valid, et_t[gidx].long().clamp(0, N_ET - 1), 0).to(dev)
        s = torch.where(valid, es_t[gidx].long().clamp(0, N_ES - 1), 0).to(dev)
        valid = valid.to(dev)
        id_vec = F.embedding(r, table, sparse=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            h = model(id_vec, c, e, s, ~valid)
        h = F.normalize(h[:, :-1].float(), dim=-1)  # position t predicts the event at t + 1
        target = r[:, 1:]
        use = valid[:, 1:] & (target > 0)
        neg = torch.randint(1, n_rows, (negatives,), device=dev)
        pos_vec = F.normalize(F.embedding(target, table, sparse=True), dim=-1)
        neg_vec = F.normalize(F.embedding(neg, table, sparse=True), dim=-1)
        hq = h[use]
        logit_pos = (hq * pos_vec[use]).sum(-1, keepdim=True) / temperature
        logit_neg = hq @ neg_vec.T / temperature
        logit_neg = logit_neg.masked_fill(neg[None, :] == target[use][:, None], float("-inf"))  # accidental hits
        loss = -F.log_softmax(torch.cat([logit_pos, logit_neg], 1), dim=1)[:, 0].mean()
        if all_action > 1:  # offsets 2..K (offset 1 is the next-item loss above): softplus(logsumexp(negatives) - positive)
            lse_neg = torch.logsumexp(h @ neg_vec.T / temperature, dim=-1)  # [batch, width - 1], shared by every offset
            aa_sum, aa_n = h.new_zeros(()), h.new_zeros(())
            for k in range(2, min(all_action, h.shape[1]) + 1):
                tgt = r[:, k:]
                use_k = valid[:, k:] & (tgt > 0)
                pos_k = (h[:, :h.shape[1] - k + 1] * F.normalize(F.embedding(tgt, table, sparse=True), dim=-1)).sum(-1) / temperature
                aa_sum = aa_sum + (F.softplus(lse_neg[:, :h.shape[1] - k + 1] - pos_k) * use_k).sum()
                aa_n = aa_n + use_k.sum()
            loss = loss + all_action_weight * aa_sum / aa_n.clamp(min=1.0)
        opt.zero_grad(set_to_none=True)
        table.grad = None
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        with torch.no_grad():  # row-wise Adagrad on the touched rows
            g = table.grad.coalesce()
            gi, gv = g.indices()[0], g.values()
            accum.index_add_(0, gi, (gv * gv).mean(1))
            table.index_add_(0, gi, -emb_lr * gv / (accum[gi].sqrt()[:, None] + 1e-8))
        loss_avg = 0.98 * loss_avg + 0.02 * loss.item() if step else loss.item()
        if time.time() - last_log > 60 or step == steps - 1:
            last_log = time.time()
            print(json.dumps({"step": step + 1, "of": steps, "loss": round(loss_avg, 4), "targets": int(use.sum()),
                              "minutes": round((time.time() - started) / 60, 1)}), flush=True)
    vectors = F.normalize(table.detach()[1:], dim=-1).half().cpu().numpy()
    np.save(out / "items.npy", vocab.astype(np.int64))
    np.save(out / "vectors.npy", vectors)
    np.save(out / "table_raw.npy", table.detach().half().cpu().numpy())  # the model input scale (row 0 = OOV), for user-state scoring
    torch.save(model.state_dict(), out / "next_item.pt")
    (out / "run.json").write_text(json.dumps({"splits": [str(p) for p in splits], "min_count": min_count, "dim": dim,
                                              "layers": layers, "heads": heads, "negatives": negatives,
                                              "temperature": temperature, "epochs": epochs, "lr": lr, "emb_lr": emb_lr,
                                              "all_action": all_action, "all_action_weight": all_action_weight,
                                              "init": str(init_dir) if init_dir else None, "vocabulary": int(len(vocab)),
                                              "final_loss": loss_avg}, indent=2) + "\n")
    print(json.dumps({"done": True, "minutes": round((time.time() - started) / 60, 1)}), flush=True)


if __name__ == "__main__":
    main()
